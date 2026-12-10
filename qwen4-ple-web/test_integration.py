"""End-to-end Qwen4 graph with a real HTTP Range origin and no local PLE shard.

Set PYTHONPATH to pinned llama.cpp's gguf-py. See README for fixture build.
"""
import argparse
from contextlib import contextmanager
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import subprocess
import tempfile
from threading import Thread
import os
import pty
import fcntl
import select
import struct
import sys
import termios
import time

from relay import DiskRanges, Handler as RelayHandler, Server as RelayServer

import numpy as np
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType, quantize


PLE = "per_layer_token_embd.weight"


def write_gguf(writer, path):
    writer.write_header_to_file(path)
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def fixture(source, directory):
    data = GGUFReader(source)
    local = directory / "tiny-qwen4-00001-of-00002.gguf"
    table = directory / "tiny-qwen4-00002-of-00002.gguf"
    kept = [t for t in data.tensors if not t.name.startswith("per_layer_token_embd.")]
    w = GGUFWriter(None, "qwen4exp")
    for k, v in data.fields.items():
        if not v.types or k in {"general.architecture", "general.alignment"} or k.startswith("split."):
            continue
        w.add_key_value(k, v.contents(), v.types[0], v.types[1] if len(v.types) > 1 else None)
    for t in kept:
        w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
    w.add_uint16("split.no", 0)
    w.add_uint16("split.count", 2)
    w.add_int32("split.tensors.count", len(kept) + 1)
    write_gguf(w, local)
    w = GGUFWriter(None, "qwen4exp")
    original = next(t for t in data.tensors if t.name == PLE)
    w.add_tensor(PLE, quantize(original.data, GGMLQuantizationType.BF16), raw_dtype=GGMLQuantizationType.BF16)
    w.add_uint16("split.no", 1)
    w.add_uint16("split.count", 2)
    w.add_int32("split.tensors.count", len(kept) + 1)
    write_gguf(w, table)
    return local, table


@contextmanager
def origin(data, offset):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            m = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
            if not m:
                self.send_error(416)
                return
            first, last = map(int, m.groups())
            if not 0 <= first <= last < len(data):
                self.send_error(416)
                return
            requests.append((self.path, first, last))
            bad = first > 0 and self.path in ("/bad-range", "/full-body")
            code = 200 if bad and self.path == "/full-body" else 206
            self.send_response(code)
            if code == 206:
                reported = first + int(bad)
                self.send_header("Content-Range", f"bytes {reported}-{last}/{len(data)}")
            self.send_header("Content-Length", str(last - first + 1))
            self.send_header("ETag", '"test-immutable"')
            self.end_headers()
            body = data[first:last + 1]
            if first >= offset and self.path == "/zero-rows":
                body = bytes(len(body))
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        t = Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", requests
        finally:
            server.shutdown()
            t.join()


def run(exe, *args):
    return subprocess.run([str(Path(exe).resolve()), *map(str, args)], capture_output=True, timeout=30)


def require_ok(result):
    assert result.returncode == 0, result.stderr[-6000:].decode(errors="replace")
    return result.stdout


def main():
    p = argparse.ArgumentParser()
    p.add_argument("fixture", type=Path)
    p.add_argument("decode", type=Path)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--completion", type=Path)
    p.add_argument("--platform", action="store_true", help="Exercise the relay, shared launcher and curses TUI")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        local, table = fixture(args.fixture, directory)
        data = table.read_bytes()
        tensor = GGUFReader(table).tensors[0]
        offset, stride = tensor.data_offset, int(tensor.shape[0]) * 2
        ids = [30, 31, 90, 500, 30, 91]
        with origin(data, offset) as (url, requests):
            want = require_ok(run(args.decode, local, table))
            assert len(want) > 100
            def completion(ple):
                return run(args.completion, "-m", local, "--ple", ple, "-p",
                           "test prompt for the remote table", "-n", 4, "--temp", "0", "-ngl", "0",
                           "-c", "128", "-t", "2", "-no-cnv", "--no-warmup", "--no-display-prompt", "--ignore-eos")
            cli_local = require_ok(completion(table)) if args.completion else None
            table.unlink()
            if args.baseline:
                red = run(args.baseline, local, url + "/table")
                assert red.returncode == 2 and not requests, red.stderr.decode(errors="replace")
                print("RED: upstream aborts loading without a local PLE shard (no HTTP reads).")
            got = require_ok(run(args.decode, local, url + "/table"))
            assert want == got, "the complete output logits differ"
            assert set(directory.iterdir()) == {local}, "a local table was materialized"
            served = sum(b - a + 1 for path, a, b in requests if path == "/table")
            assert 4096 < served < len(data)
            assert all(a == 0 or ((a - offset) % stride == 0 and (b - a + 1) % stride == 0)
                       for path, a, b in requests if path == "/table")
            print(f"GREEN: {len(got)//4} logits bit-identical; {served}/{len(data)} table bytes served; no local PLE.")
            if args.completion:
                cli_remote = require_ok(completion(url + "/cli"))
                assert cli_local == cli_remote and cli_remote.strip(), (cli_local, cli_remote)
                assert any(path == "/cli" and a > 0 for path, a, _ in requests)
                print(f"CLI: identical deterministic generation through llama-completion: {cli_remote.strip()!r}.")
            mutated = require_ok(run(args.decode, local, url + "/zero-rows"))
            assert mutated != want, "test is insensitive to changing the fetched rows"
            print("CONTROL: serving different row bytes changes the logits.")
            for path in ("/bad-range", "/full-body"):
                bad = run(args.decode, local, url + path)
                assert bad.returncode == 4 and not bad.stdout and b"invalid range response" in bad.stderr, bad.stderr
            print("NEGATIVE: wrong Content-Range and HTTP 200 fail decode, with no logits.")

            probe = require_ok(run(args.decode, "--probe", url + "/probe", *ids))
            expected = b"".join(data[offset + i*stride:offset + (i+1)*stride] for i in ids)
            assert probe == expected
            reads = [(a, b) for path, a, b in requests if path == "/probe"]
            assert len(reads) == 4, reads  # header + 3 coalesced ranges, no rereads on second pass
            print(f"ROWS: exact ordering and BF16 data, coalescing + RAM hits; SHA-256 {sha256(probe).hexdigest()}.")

        if args.platform:
            assert args.completion, "--platform needs --completion"
            check_platform(args, local, table, data, desired=want)



def check_platform(args, local, table, data, desired):
    launcher = Path(__file__).resolve().parents[1] / "iw.py"
    flags = ["--llama", str(args.completion.resolve()), "--path", str(local),
             "--prompt", "test prompt for the remote table", "--tokens", "8", "--threads", "2", "--context", "128"]
    table.write_bytes(data)
    prefix = [sys.executable, str(launcher)]
    disk = subprocess.run(prefix + ["run", "--source", "disk", *flags], capture_output=True, timeout=30)
    ram = subprocess.run(prefix + ["run", "--source", "ram", *flags], capture_output=True, timeout=30)
    assert require_ok(disk) == require_ok(ram) and disk.stdout.strip()
    # Isolate the relay's only copy from the path that llama.cpp auto-discovers.
    remote = table.with_name("relay-only.gguf")
    table.rename(remote)
    source = DiskRanges(remote)
    calls = []
    class SlowHandler(RelayHandler):
        def reply(self, ranges, batch):
            calls.append(("POST" if batch else "GET", len(ranges)))
            time.sleep(0.12)
            super().reply(ranges, batch)

        def log_message(self, *args):
            pass

    try:
        with RelayServer(("127.0.0.1", 0), source) as server:
            server.RequestHandlerClass = SlowHandler
            t = Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/table"
                batched = require_ok(run(args.decode, local, url))
                assert batched == desired
                naive = sum(num for _, num in calls)
                assert any(kind == "POST" and num > 1 for kind, num in calls) and len(calls) < naive
                print(f"RELAY: {len(calls)} HTTP requests instead of {naive} individual ranges; identical logits.")
                opts = ["--source", "web", "--origin", url, *flags]
                cli = subprocess.run(prefix + ["run", *opts], capture_output=True, timeout=30)
                hot = subprocess.run(prefix + ["run", *opts, "--backbone", "ram"], capture_output=True, timeout=30)
                assert require_ok(cli) == require_ok(hot) == disk.stdout, (cli.stdout, hot.stdout, disk.stdout)
                print("LAUNCHER: same output from disk, resident RAM and remote table (with mmap or RAM backbone).")
                terminal_test(prefix + ["tui", *opts])
            finally:
                server.shutdown()
                t.join()
    finally:
        source.file.close()


def terminal_test(cmd):
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 32, 140, 0, 0))
    proc = subprocess.Popen(cmd, stdin=slave, stdout=slave, stderr=slave,
                            env={**os.environ, "TERM": "xterm-256color"})
    os.close(slave)
    seen = b""

    def wait_for(marker):
        nonlocal seen
        end = time.monotonic() + 25
        while marker not in seen and time.monotonic() < end:
            if select.select([master], [], [], .2)[0]:
                try:
                    seen += os.read(master, 131072)
                except OSError:
                    break
        assert marker in seen, seen[-4000:]

    try:
        wait_for(b"CONFIGURA")
        os.write(master, b"r")
        wait_for(b"Executando")
        wait_for(b"Buscando linhas PLE")
        wait_for(b"Web:")
        assert "Concluído".encode() not in seen, "metrics were not visible before exit"
        wait_for("Concluído".encode())
        assert b"Web:" in seen and b"RAM do processo" in seen
        os.write(master, b"q")
        assert proc.wait(timeout=5) == 0
        print("TUI: PTY showed an actual PLE HTTP wait, then completion.")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        os.close(master)


if __name__ == "__main__":
    main()
