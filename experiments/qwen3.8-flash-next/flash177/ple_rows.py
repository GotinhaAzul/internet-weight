"""Qwen3.8 Flash-Next PLE row transport. It returns bytes, not model inference.

Server binds loopback, intended for SSH forwarding or an authenticated HTTPS
reverse proxy. Public CLI verifies the table file against the pinned LFS hash.
"""
import argparse
from dataclasses import dataclass
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import struct
from urllib.parse import urlsplit

MAX_ROWS = 4096
PATH = '/v1/ple/rows'
HEADER_PATH = '/v1/ple/header'
HEADER_SHA256 = '60a762da9127f76c0a895de009e7245566708ee638c2ae57f0c12b20ae948e4d'
REQ = 'application/vnd.internet-weight.ple-row-ids'
RESP = 'application/vnd.internet-weight.ple-row-data'
PIN = Path(__file__).resolve().parent.parent / 'hf-177.json'


@dataclass(frozen=True)
class Table:
    identity: str
    rows: int
    stride: int
    start: int
    size: int


def pinned_table():
    meta = json.loads(PIN.read_text())
    shard, = (e for e in meta['siblings']
              if e['rfilename'].startswith('IQ3_S/') and e['rfilename'].endswith('00002-of-00002.gguf'))
    rows, stride = 320001536, 90
    start = shard['size'] - rows * stride
    if start != 192:
        raise ValueError('Unexpected pinned PLE table layout')
    return Table(shard['lfs']['sha256'], rows, stride, start, shard['size'])


class PLEClient:
    # httpx provides pooling; import only on this side so the server is stdlib.
    def __init__(self, base, table, token=None, timeout=20):
        import httpx
        parsed = urlsplit(base)
        loopback = parsed.hostname in {'127.0.0.1', '::1', 'localhost'}
        if (not parsed.hostname or parsed.username is not None or parsed.password is not None
                or parsed.query or parsed.fragment or parsed.scheme not in {'http', 'https'}
                or (not loopback and parsed.scheme != 'https')):
            raise ValueError('Use a loopback HTTP URL or a verified HTTPS URL for PLE rows')
        self.base = base.rstrip('/')
        self.url = self.base + PATH
        self.table = table
        self.stats = {'requests': 0, 'request_body_bytes': 0, 'response_body_bytes': 0}
        self.headers = {
            'Content-Type': REQ,
            'Accept': RESP,
            'Accept-Encoding': 'identity',
            'X-PLE-Table': table.identity,
        }
        if token:
            self.headers['Authorization'] = 'Bearer ' + token
        self.client = httpx.Client(timeout=timeout, trust_env=False, follow_redirects=False)

    def fetch(self, ids):
        ids = tuple(ids)
        if not ids:
            return b''
        if (len(ids) > MAX_ROWS or len(set(ids)) != len(ids)
                or any(type(idx) is not int or not 0 <= idx < self.table.rows for idx in ids)):
            raise ValueError('Invalid PLE row batch')
        body = struct.pack(f'<{len(ids)}I', *ids)
        size = len(ids) * self.table.stride
        self.stats['requests'] += 1
        self.stats['request_body_bytes'] += len(body)
        with self.client.stream('POST', self.url, content=body, headers=self.headers) as response:
            if (response.status_code != 200 or response.headers.get('X-PLE-Table') != self.table.identity
                    or response.headers.get('Content-Type') != RESP
                    or response.headers.get('Content-Encoding', 'identity') != 'identity'
                    or response.headers.get('Content-Length') != str(size)):
                raise ValueError(f'PLE row server rejected the exact batch contract (HTTP {response.status_code})')
            data = bytearray()
            for chunk in response.iter_raw():
                self.stats['response_body_bytes'] += len(chunk)
                if len(data) + len(chunk) > size:
                    raise ValueError('Oversized PLE row response')
                data.extend(chunk)
        if len(data) != size:
            raise ValueError('Incomplete PLE row response')
        return data

    def header(self):
        with self.client.stream('GET', self.base + HEADER_PATH, headers=self.headers) as r:
            if (r.status_code != 200 or r.headers.get('X-PLE-Table') != self.table.identity
                    or r.headers.get('Content-Encoding', 'identity') != 'identity'
                    or r.headers.get('Content-Length') != str(self.table.start)):
                raise ValueError(f'PLE header server rejected the exact table contract (HTTP {r.status_code})')
            data = bytearray()
            for chunk in r.iter_raw():
                if len(data) + len(chunk) > self.table.start:
                    raise ValueError('Oversized PLE header')
                data.extend(chunk)
        if len(data) != self.table.start or hashlib.sha256(data).hexdigest() != HEADER_SHA256:
            raise ValueError('Wrong pinned GGUF header from PLE server')
        return data

    def close(self):
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def install_rows(fd, table, seen, requested, client):
    """Populate a sparse GGUF backing file. Publish seen IDs only on success."""
    ids = tuple(sorted(set(requested).difference(seen)))
    data = memoryview(client.fetch(ids))
    for pos, idx in enumerate(ids):
        a = pos * table.stride
        if os.pwrite(fd, data[a:a + table.stride], table.start + idx * table.stride) != table.stride:
            raise IOError('short batched PLE row write')
    seen.update(ids)
    return len(ids)


def open_verified(path, table):
    f = path.open('rb')
    try:
        if os.fstat(f.fileno()).st_size != table.size:
            raise ValueError('PLE file size differs from pinned table')
        h = hashlib.sha256()
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
        if not hmac.compare_digest(h.hexdigest(), table.identity):
            raise ValueError('PLE file hash differs from pinned table')
        return f
    except BaseException:
        f.close()
        raise


def make_server(file, table, port=0, token=None):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def setup(self):
            super().setup()
            self.connection.settimeout(10)
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        def reject(self, code):
            self.close_connection = True
            self.send_response(code)
            self.send_header('Content-Length', '0')
            self.send_header('Connection', 'close')
            self.end_headers()

        def authorized(self):
            if token and not hmac.compare_digest(self.headers.get('Authorization', '').encode(), ('Bearer ' + token).encode()):
                self.reject(401)
                return False
            if self.headers.get('X-PLE-Table') != table.identity:
                self.reject(409)
                return False
            return True

        def data(self, body, media):
            self.send_response(200)
            self.send_header('Content-Type', media)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('X-PLE-Table', table.identity)
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != HEADER_PATH:
                return self.reject(404)
            if self.authorized():
                header = os.pread(file.fileno(), table.start, 0)
                if len(header) != table.start:
                    return self.reject(500)
                self.data(header, 'application/octet-stream')

        def do_POST(self):
            if self.path != PATH:
                return self.reject(404)
            if not self.authorized():
                return
            raw_len = self.headers.get('Content-Length', '')
            if (self.headers.get('Content-Type') != REQ or self.headers.get('Transfer-Encoding')
                    or not raw_len.isascii() or not raw_len.isdecimal() or len(raw_len) > 5):
                return self.reject(400)
            length = int(raw_len)
            if not 4 <= length <= 4 * MAX_ROWS or length % 4:
                return self.reject(400)
            raw = self.rfile.read(length)
            if len(raw) != length:
                return self.reject(400)
            ids = struct.unpack(f'<{length // 4}I', raw)
            if max(ids) >= table.rows or len(ids) != len(set(ids)):
                return self.reject(400)
            data = bytearray()
            for idx in ids:
                row = os.pread(file.fileno(), table.stride, table.start + idx * table.stride)
                if len(row) != table.stride:
                    return self.reject(500)
                data.extend(row)
            self.data(data, RESP)

        def log_message(self, *args):
            pass  # Never log row IDs, request bodies, or credentials.

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--table', type=Path, required=True, help='Verified second GGUF shard, on the server only')
    p.add_argument('--port', type=int, default=8766)
    args = p.parse_args()
    token = os.environ.get('IW_PLE_TOKEN')
    table = pinned_table()
    with open_verified(args.table, table) as f, make_server(f, table, args.port, token) as server:
        print(f'Verified table {table.identity}; serving http://127.0.0.1:{server.server_port}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
