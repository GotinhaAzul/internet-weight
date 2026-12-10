"""Local HTTP + subprocess regression for the Q4 Web → RAM entry point."""
import hashlib
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from threading import Thread
from urllib.parse import urlsplit

from web_gguf import fetch_ranges

ROOT = Path(__file__).resolve().parent
DATA = b"GGUF" + bytes(range(256)) * 256
CHUNK = 8192


def main():
    if not hasattr(os, "memfd_create"):
        print("SKIP: memfd is a Linux feature")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, help="optional small Gemma4 Q4 GGUF for a native A/B")
    parser.add_argument("--llama", type=Path, help="llama-completion binary for the native A/B")
    args = parser.parse_args()
    if bool(args.fixture) != bool(args.llama):
        parser.error("pass --fixture and --llama together")
    data = args.fixture.read_bytes() if args.fixture else DATA
    if len(data) <= CHUNK:
        parser.error("fixture must be larger than the simulated cutoff")
    sha_data = hashlib.sha256(data).hexdigest()
    seen = []

    class Origin(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            request_range = self.headers.get("Range")
            route = urlsplit(self.path).path
            seen.append((route, request_range))
            if route.startswith("/parallel"):
                match = re.fullmatch(r"bytes=(\d+)-(\d+)", request_range or "")
                if not match:
                    self.send_error(416)
                    return
                lo, hi = map(int, match.groups())
                if not 0 <= lo <= hi < len(data):
                    self.send_error(416)
                    return
                body = data[lo:hi+1]
                if route == "/parallel-corrupt":
                    body = bytes([body[0]^1])+body[1:]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {lo}-{hi}/{len(data)}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/resume" and request_range is None:
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data[:CHUNK])
                self.wfile.flush()
                self.connection.shutdown(socket.SHUT_WR)
                return
            start = CHUNK if request_range else 0
            self.send_response(206 if request_range else 200)
            if start:
                self.send_header("Content-Range", f"bytes {start}-{len(data)-1}/{len(data)}")
            self.send_header("Content-Length", str(len(data)-start))
            self.end_headers()
            self.wfile.write(data[start:])

    scratch=ROOT/".tmp"
    scratch.mkdir(exist_ok=True)
    with ThreadingHTTPServer(("127.0.0.1", 0), Origin) as http, tempfile.TemporaryDirectory(dir=scratch) as tmp:
        thread = Thread(target=http.serve_forever, daemon=True)
        thread.start()
        assert not list(Path(tmp).iterdir())
        try:
            native_fd_probe = (
                "import fcntl,hashlib,os,sys; "
                "assert sys.argv[1]=='-m' and sys.argv[2].startswith('/proc/self/fd/'); "
                "fd=int(sys.argv[2].rsplit('/',1)[1]); "
                "assert fcntl.fcntl(fd,getattr(fcntl,'F_GET_SEALS',1034))&0x0008; "
                "assert 'memfd:internet-weight-gguf' in os.readlink(sys.argv[2]); "
                "print(hashlib.sha256(open(sys.argv[2],'rb').read()).hexdigest())"
            )
            probe = Path(tmp)/"probe"
            probe.write_text(f"#!{sys.executable}\n{native_fd_probe}\n")
            probe.chmod(0o700)
            def probe_run(route, sha=sha_data, extra=()):
                return subprocess.run([sys.executable, str(ROOT/"web_gguf.py"),
                    "--url", f"http://127.0.0.1:{http.server_port}{route}", "--size", str(len(data)),
                    "--sha256", sha, *extra, "--", str(probe)],
                    cwd=tmp, capture_output=True, text=True, timeout=15)
            red = probe_run("/bad-digest", "0"*64)
            assert red.returncode == 2 and not red.stdout and "SHA-256" in red.stderr, red
            green = probe_run("/resume")
            assert green.returncode == 0 and green.stdout.strip() == sha_data, green
            assert ("/resume", f"bytes={CHUNK}-{len(data)-1}") in seen, seen
            ready = [json.loads(line) for line in green.stderr.splitlines() if line.startswith("{")][-1]
            assert ready["iw_event"] == "download_ready" and ready["checkpoint_bytes"] == len(data)
            assert set(Path(tmp).iterdir()) == {probe}
            print("RED: incorrect digest stops before the loader; GREEN: interrupted download resumes, "
                  "and the loader sees exactly the verified bytes in sealed anonymous RAM.")
            corrupt=probe_run("/parallel-corrupt",extra=("--ranges","4"))
            assert corrupt.returncode==2 and not corrupt.stdout and "SHA-256" in corrupt.stderr,corrupt
            ranged=probe_run("/parallel",extra=("--ranges","4"))
            assert ranged.returncode==0 and ranged.stdout.strip()==sha_data,ranged
            fd=os.memfd_create("parallel-test")
            try:
                offsets=list(range(0,len(data),CHUNK))
                prefix=len(seen)
                fetched=fetch_ranges(fd,f"http://127.0.0.1:{http.server_port}/parallel",
                                     len(data),sha_data,lambda *_:None,4,page_bytes=CHUNK)
                assert fetched==len(offsets) and os.pread(fd,len(data),0)==data
                assert sorted(x[1] for x in seen[prefix:])==sorted(
                    f"bytes={start}-{min(start+CHUNK,len(data))-1}" for start in offsets)
            finally:
                os.close(fd)
            print("Parallel HTTP: corrupted 206 rejected before exec; valid pages reconstructed the pinned sealed memfd.")
            if args.fixture:
                from iw import Config, command
                opts = dict(model="gemma-q4", llama=str(args.llama.resolve()), tokens="4",
                            context="128", threads="2", prompt="test prompt")
                def invoke(cmd):
                    return subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, timeout=30,
                                          env={**os.environ, "IW_TELEMETRY": "1"})
                disk = invoke(command(Config(source="disk", path=str(args.fixture.resolve()), **opts)))
                ram = invoke(command(Config(source="ram", path=str(args.fixture.resolve()), **opts)))
                web = command(Config(source="web", **opts))
                # The public preset is fixed; supply the fixture's content identity
                # to the very same launcher wrapper for this isolated test origin.
                web[3:3] = ["--url", f"http://127.0.0.1:{http.server_port}/complete",
                            "--size", str(len(data)), "--sha256", sha_data]
                remote = invoke(web)
                def ids(proc):
                    assert proc.returncode == 0, proc.stderr
                    rows = [json.loads(line) for line in proc.stderr.splitlines() if line.startswith("{")]
                    return [row["token_id"] for row in rows if row.get("iw_event") == "token"]
                tokens = ids(disk)
                assert len(tokens) == 4 and tokens == ids(ram) == ids(remote)
                assert set(Path(tmp).iterdir()) == {probe}
                print("NATIVE A/B: disk, resident RAM and HTTP→RAM gave the same token IDs:", tokens)

        finally:
            http.shutdown()
            thread.join()


if __name__ == "__main__":
    main()
