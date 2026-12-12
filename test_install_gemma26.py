"""Offline installer checks. Run: python3 -m unittest test_install_gemma26."""
from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from install_gemma26 import Asset, download


@contextmanager
def origin(blob):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            start, end = map(int, self.headers['Range'].split('=')[1].split('-'))
            seen.append((start, end))
            body = blob[start:end + 1]
            self.send_response(206)
            self.send_header('Content-Range', f'bytes {start}-{end}/{len(blob)}')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as http:
        server = threading.Thread(target=http.serve_forever, daemon=True)
        server.start()
        try:
            yield f'http://127.0.0.1:{http.server_port}/weights', seen
        finally:
            http.shutdown()
            server.join()


class InstallerTest(unittest.TestCase):
    def test_partial_resume_then_offline_has_no_requests(self):
        blob = b'GGUF' + bytes(range(96))
        with TemporaryDirectory() as path, origin(blob) as (url, seen), patch('install_gemma26.CHUNK', 16):
            spec = Asset(url, 'test.gguf', len(blob), hashlib.sha256(blob).hexdigest())
            dest = Path(path)
            partial = download(spec, dest, target=43, progress=False)
            self.assertEqual(partial.read_bytes(), blob[:43])
            self.assertFalse((dest / spec.name).exists())
            with self.assertRaisesRegex(ValueError, 'Offline'):
                download(spec, dest, offline=True)
            self.assertEqual(seen, [(0, 15), (16, 31), (32, 42)])
            local = download(spec, dest, progress=False)
            self.assertEqual(seen[3], (43, 58))
            self.assertEqual(local.read_bytes(), blob)
            self.assertFalse(partial.exists())
            n = len(seen)
            self.assertEqual(download(spec, dest, offline=True, progress=False), local)
            self.assertEqual(len(seen), n)

    def test_bad_partial_never_promoted(self):
        blob = b'GGUF' + b'valid' * 8
        with TemporaryDirectory() as path, origin(blob) as (url, _):
            spec = Asset(url, 'test.gguf', len(blob), hashlib.sha256(blob).hexdigest())
            dest = Path(path)
            partial = download(spec, dest, target=8, progress=False)
            partial.write_bytes(b'invalid!')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                download(spec, dest, progress=False)
            self.assertFalse((dest / spec.name).exists())


if __name__ == '__main__':
    unittest.main()
