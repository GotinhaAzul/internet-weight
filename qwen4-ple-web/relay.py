#!/usr/bin/env python3
"""Serve one local PLE GGUF as immutable byte ranges, with optional grouped reads."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import os
import re
import socket
import struct
import sys
from threading import BoundedSemaphore

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weight_sources import DiskRanges

MAX_RANGES = 32
MAX_BODY = 8 * 1024**2
MAX_JOBS = 16


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, source):
        self.source = source
        self.identity = self.fingerprint()
        raw = self.identity
        self.etag = '"' + "-".join(f"{n:x}" for n in raw) + '"'
        self.slots = BoundedSemaphore(MAX_JOBS)
        super().__init__(address, Handler)

    def fingerprint(self):
        f = os.fstat(self.source.file.fileno())
        return f.st_ino, f.st_size, f.st_mtime_ns, f.st_ctime_ns

    def process_request(self, connection, address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(connection)
            return
        try:
            super().process_request(connection, address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, connection, address):
        try:
            connection.settimeout(10)
            super().process_request_thread(connection, address)
        finally:
            self.slots.release()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def send_error(self, code, message=None, explain=None):
        self.close_connection = True
        return super().send_error(code, message, explain)

    def reply(self, ranges, batch):
        obj = self.server
        total = sum(n for _, n in ranges)
        if (not ranges or total > MAX_BODY or
                any(start + n > obj.source.size or n <= 0 for start, n in ranges)):
            self.send_error(416)
            return
        if obj.fingerprint() != obj.identity:
            self.send_error(409, "Table changed; restart the relay")
            return
        try:
            payloads = [obj.source.read(start, n) for start, n in ranges]
        except (OSError, ValueError):
            self.send_error(500, "Cannot read the table")
            return
        if obj.fingerprint() != obj.identity:
            self.send_error(409, "Table changed while reading")
            return
        self.send_response(200 if batch else 206)
        if not batch:
            start, n = ranges[0]
            self.send_header("Content-Range", f"bytes {start}-{start+n-1}/{obj.source.size}")
        self.send_header("X-IW-Batch", "iw1")
        self.send_header("ETag", obj.etag)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Cache-Control", "private, no-store")
        self.send_header("Content-Length", str(total))
        self.end_headers()
        try:
            for data in payloads:
                self.wfile.write(data)
        except (OSError, socket.timeout):
            self.close_connection = True

    def do_GET(self):
        if self.path != "/table":
            self.send_error(404)
            return
        match = re.fullmatch(r"bytes=(\d{1,19})-(\d{1,19})", self.headers.get("Range", ""))
        if not match:
            self.send_error(416)
            return
        lo, hi = map(int, match.groups())
        self.reply([(lo, hi - lo + 1)], batch=False)

    def do_POST(self):
        if self.path != "/table":
            self.send_error(404)
            return
        raw_size = self.headers.get("Content-Length", "")
        if self.headers.get("Transfer-Encoding") or not re.fullmatch(r"\d{1,3}", raw_size):
            self.send_error(400)
            return
        n = int(raw_size)
        if not 20 <= n <= 8 + 12 * MAX_RANGES:
            self.send_error(400)
            return
        data = self.rfile.read(n)
        if len(data) != n or data[:4] != b"IWB1":
            self.send_error(400)
            return
        count, = struct.unpack_from("<I", data, 4)
        if not 1 <= count <= MAX_RANGES or n != 8 + count * 12:
            self.send_error(400)
            return
        self.reply(list(struct.iter_unpack("<QI", data[8:])), batch=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", type=Path)
    p.add_argument("--bind", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    source = DiskRanges(args.table)
    try:
        with Server((args.bind, args.port), source) as server:
            print(f"Serving one PLE table on http://{args.bind}:{server.server_port}/table", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        source.file.close()


if __name__ == "__main__":
    main()
