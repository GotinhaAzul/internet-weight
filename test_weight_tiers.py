"""Exercise Gemma BF16's real HTTP, disk and RAM readers without model downloads."""
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.parse import urlsplit

from engine import Weights
from weight_cache import WeightCache
from weight_sources import RamRanges


def main():
    header = json.dumps({
        "model.language_model.embed_tokens.weight": {
            "dtype": "BF16", "shape": [2, 16], "data_offsets": [0, 64],
        }
    }).encode()
    data = len(header).to_bytes(8, "little") + header + bytes(range(64))
    first, second = (8+len(header), 32), (8+len(header)+32, 32)
    requests = []
    corrupt_remote = set()

    class Origin(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            match = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
            if urlsplit(self.path).path != "/model.safetensors" or match is None:
                return self.send_error(416)
            a, b = map(int, match.groups())
            if not 0 <= a <= b < len(data):
                return self.send_error(416)
            raw = data[a:b+1]
            key = (a, len(raw))
            requests.append(key)
            if key in corrupt_remote:
                raw = bytes([raw[0]^1]) + raw[1:]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{b}/{len(data)}")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    with ThreadingHTTPServer(("127.0.0.1", 0), Origin) as server, TemporaryDirectory() as tmp:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            path = Path(tmp)/"cache"
            source = Weights(base)
            with ThreadPoolExecutor(max_workers=1) as pool:
                cache = WeightCache(path, source, create=True)
                assert cache.prepare([first], source.read_web, pool, 1)["cached_bytes"] == 32
            w = Weights(base)
            w.local_cache = WeightCache(path, w)
            w.ram_cache = RamRanges(64)
            requests.clear()  # Startup metadata is separate, not claimed offline.
            assert w.read(*first) == data[first[0]:second[0]]
            assert w.local_reads==1 and not requests
            assert w.read(*first) == data[first[0]:second[0]]
            assert w.ram_cache.hits==1 and w.local_reads==1 and not requests
            assert w.read(*second) == data[second[0]:]
            assert requests==[second]
            assert w.read(*second) == data[second[0]:]
            assert requests==[second] and w.ram_cache.hits==2

            # RAM reset simulates restart. Corrupt a known disk block.
            (path/f"{cache.key(*first)}.bin").write_bytes(b"\0"*first[1])
            w.ram_cache = RamRanges(64)
            assert w.read(*first) == data[first[0]:second[0]]
            assert w.local_fallbacks==1 and requests==[second,first]
            w.ram_cache = RamRanges(64)
            corrupt_remote.add(first)
            try:
                w.read(*first)
            except ValueError as exc:
                assert "HTTP hash does not match" in str(exc)
            else:
                raise AssertionError("Corrupt HTTP data was accepted")

            # A fully local checkpoint doesn't talk to the origin even at startup.
            requests.clear()
            p = Path(tmp)/"local"
            p.mkdir()
            (p/"model.safetensors").write_bytes(data)
            offline = Weights(base, checkpoint=p)
            assert offline.read(*second)==data[second[0]:] and not requests
        finally:
            server.shutdown()
            thread.join()

    print("PASS: offline disk; hybrid RAM → disk → HTTP; corrupt-cache fallback; corrupt-origin rejection.")
    print("Reduced fixture: no real checkpoint inference, GPU, or performance claim.")


if __name__ == "__main__":
    main()
