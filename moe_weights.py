"""Strict byte-range access to HF sharded safetensors with optional JSONL evidence."""
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import re
from threading import Lock, local
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

REPO = "google/gemma-4-26B-A4B-it"
REV = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
BASE = f"https://huggingface.co/{REPO}/resolve/{REV}"
PREFIX = "model.language_model."
BLOCK = 1 << 44


class ShardedWeights:
    def __init__(self, base_url, trace=None, telemetry=None, http2=False):
        self.base_url = base_url.rstrip("/")
        self.lock = Lock()
        self.bytes_read = self.requests = self.http_setup_s = self.http_body_s = 0
        self.local_bytes = self.local_reads = self.local_fallbacks = 0
        self.disk = self.local_cache = self.ram_cache = None
        self.inflight = self.received = 0
        self.last_live = 0
        self.handles = {}
        self.shards = []
        self.header = {}
        self.trace = open(Path(trace), "x", encoding="utf-8", buffering=1) if trace else None
        self.started = time.perf_counter()
        self.event = telemetry
        self.httpx = None
        self.clients = []
        self.session = local()
        self.transport_errors = (OSError, TimeoutError)
        if http2:
            import httpx
            import ssl
            self.httpx = httpx
            self.ssl = ssl.create_default_context()
            self.transport_errors += (httpx.HTTPError,)
        index_url = f"{self.base_url}/model.safetensors.index.json"
        with urlopen(index_url, timeout=60) as res:
            payload = res.read(8 * 1024**2 + 1)
        if len(payload) > 8 * 1024**2:
            raise ValueError("Safetensors index too large")
        index = json.loads(payload)
        self.index_stats = index.get("metadata", {})
        self.record("index", bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest(),
                    **self.index_stats)
        text_weights = {k: v for k, v in index["weight_map"].items() if k.startswith(PREFIX)}
        for shard in sorted(set(text_weights.values())):
            if not re.fullmatch(r"[A-Za-z0-9_.-]+\.safetensors", shard):
                raise ValueError(f"Unexpected safetensors filename: {shard}")
            self.shards.append(shard)
            size, endpoint, header_start = self._bootstrap(shard)
            self.handles[shard] = [size, endpoint]
            header_len = int.from_bytes(header_start, "little")
            if not 2 <= header_len <= 32_000_000:
                raise ValueError("Invalid safetensors header size")
            payload = self._range(shard, 8, header_len)
            header = json.loads(payload)
            self.record("header", shard=shard, bytes=len(payload) + 8, object_bytes=size,
                        sha256=hashlib.sha256(payload).hexdigest())
            for name, expected_shard in text_weights.items():
                if expected_shard != shard:
                    continue
                info = header[name].copy()
                info["shard"] = len(self.shards) - 1
                info["header_size"] = header_len + 8
                self.header[name] = info
        self.checkpoint_bytes = sum(item[0] for item in self.handles.values())

    def _record_locked(self, kind, **fields):
        if self.trace:
            self.trace.write(json.dumps(dict(event=kind, elapsed_s=time.perf_counter()-self.started, **fields)) + "\n")

    def record(self, kind, **fields):
        with self.lock:
            self._record_locked(kind, **fields)

    def _signed(self, shard, start, end):
        url = self.base_url + f"/{shard}?iw_range={start}-{end}"
        req = Request(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
        return urlopen(req, timeout=60)

    @contextmanager
    def _response(self, shard, start, end, direct=None):
        if self.httpx is not None:
            # A persistent connection per worker avoids concurrent mutation of
            # the H2 settings state seen under multiplexed writes.
            client = getattr(self.session, "client", None)
            if client is None:
                client = self.httpx.Client(http2=True, follow_redirects=True, max_redirects=7,
                                          verify=self.ssl, timeout=60)
                self.session.client = client
                with self.lock:
                    self.clients.append(client)
            url = direct or self.base_url + f"/{shard}?iw_range={start}-{end}"
            with client.stream("GET", url, headers={"Range": f"bytes={start}-{end}",
                                    "Accept-Encoding": "identity"}) as res:
                yield (res.status_code, res.headers, str(res.url), res.http_version,
                       res.iter_raw(chunk_size=1024**2))
        else:
            response = (urlopen(Request(direct, headers={"Range": f"bytes={start}-{end}",
                                "Accept-Encoding": "identity"}), timeout=60) if direct else
                                self._signed(shard, start, end))
            with response as res:
                yield res.status, res.headers, res.geturl(), f"HTTP/{res.version//10}.{res.version%10}", iter(
                    lambda: res.read1(1024**2), b"")

    def close(self):
        for client in self.clients:
            client.close()
        if self.trace is not None:
            self.trace.close()

    def _bootstrap(self, shard):
        last = None
        for attempt in range(3):
            try:
                began = time.perf_counter()
                with self._response(shard, 0, 7) as (status, headers, endpoint, version, chunks):
                    value = headers.get("Content-Range", "")
                    m = re.fullmatch(r"bytes 0-7/(\d+)", value)
                    if status != 206 or m is None or not 8 <= int(m[1]) < BLOCK:
                        raise ValueError(f"Origin has no exact byte ranges for {shard} (HTTP {status})")
                    body = b"".join(chunks)
                    if len(body) != 8:
                        raise ValueError(f"Incomplete bootstrap for {shard}")
                    # Reuse the HF/Xet signed endpoint in memory; never log it.
                    original = urlsplit(self.base_url)
                    redirect = urlsplit(endpoint)
                    if original.hostname != "huggingface.co" or redirect.scheme != "https" or redirect.hostname == original.hostname:
                        endpoint = None
                    self.bytes_read += 8
                    self.received += 8
                    self.requests += 1
                    self.record("http", shard=shard, start=0, end=7, bytes=8,
                                attempt=attempt+1, status=206, http_version=version,
                                wall_s=time.perf_counter()-began)
                    return int(m[1]), endpoint, body
            except self.transport_errors as exc:
                if isinstance(exc, HTTPError):
                    exc.close()
                last = exc
                time.sleep(attempt)
        raise IOError(f"Unable to fetch shard header {shard}: {type(last).__name__}")

    def _traffic(self, *, delta=0, inflight=0, force=False):
        if self.event is None:
            return
        with self.lock:
            self.received += delta
            self.inflight += inflight
            now = time.perf_counter()
            if force or now-self.last_live >= .25:
                self.last_live = now
                self.event("io", web_received_bytes=self.received, web_inflight=self.inflight,
                           range_requests=self.requests, local_checkpoint_bytes=0,
                           ram_hits=self.ram_cache.hits if self.ram_cache else 0)

    def _range(self, shard, start, length):
        size, endpoint = self.handles[shard]
        end = start + length - 1
        if not 0 <= start <= end < size:
            raise ValueError(f"Out-of-bounds read: {shard} {start}-{end}")
        self._traffic(inflight=1)
        try:
            for n in range(4):
                started = time.perf_counter()
                status = None
                try:
                    direct = endpoint if n < 2 else None
                    with self._response(shard, start, end, direct) as (status, headers, _, version, chunks):
                        setup = time.perf_counter() - started
                        if status != 206 or headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                            raise IOError(f"Wrong HTTP range {shard}:{start}-{end} (HTTP {status})")
                        if headers.get("Content-Encoding", "identity") != "identity":
                            raise IOError(f"Unexpected range encoding {shard}:{start}-{end}")
                        result = bytearray(length)
                        view = memoryview(result)
                        offset = 0
                        for chunk in chunks:
                            got = len(chunk)
                            if got > length-offset:
                                raise IOError(f"Oversized HTTP range {shard}:{start}-{end}")
                            view[offset:offset+got] = chunk
                            offset += got
                            self._traffic(delta=got)
                        if offset != length:
                            raise IOError(f"Incomplete HTTP range {shard}:{start}-{end}")
                        elapsed = time.perf_counter() - started
                    with self.lock:
                        self.bytes_read += length
                        self.requests += 1
                        self.http_setup_s += setup
                        self.http_body_s += elapsed-setup
                        self._record_locked("http", shard=shard, start=start, end=end, bytes=length,
                                            status=206, attempt=n+1, setup_s=setup, body_s=elapsed-setup,
                                            wall_s=elapsed, direct=bool(direct), http_version=version)
                    return result
                except self.transport_errors as exc:
                    status = exc.code if isinstance(exc, HTTPError) else status
                    if isinstance(exc, HTTPError):
                        exc.close()
                    self.record("http_error", shard=shard, start=start, end=end, attempt=n+1,
                                status=status, error=type(exc).__name__, wall_s=time.perf_counter()-started)
                    if n == 3:
                        raise IOError(f"HTTP read failed {shard}:{start}-{end} ({type(exc).__name__} {status})") from None
                    time.sleep(.2*(n+1))
        finally:
            self._traffic(inflight=-1, force=True)

    def read(self, start, length):
        i, offset = divmod(start, BLOCK)
        key = start, length
        if self.ram_cache is not None:
            raw = self.ram_cache.get(key)
            if raw is not None:
                return raw
        raw = self._range(self.shards[i], offset, length)
        if self.ram_cache is not None:
            self.ram_cache.put(key, raw)
        return raw

    def span(self, name, first=None, count=None):
        info = self.header[PREFIX+name]
        shape = info["shape"]
        lo, hi = info["data_offsets"]
        width = {"BF16": 2, "F32": 4, "F16": 2}[info["dtype"]]
        if hi-lo != math.prod(shape)*width:
            raise ValueError(f"Invalid tensor length: {name}")
        if first is not None:
            if first < 0 or count <= 0 or first+count > shape[0]:
                raise ValueError(f"Invalid rows for {name}")
            stride = math.prod(shape[1:])*width
            lo, hi = lo+first*stride, lo+(first+count)*stride
            shape = [count, *shape[1:]]
        header_size = info["header_size"]
        if lo < 0 or hi+header_size > self.handles[self.shards[info["shard"]]][0]:
            raise ValueError(f"Tensor extends outside shard: {name}")
        base = info["shard"]*BLOCK+header_size
        return base+lo, base+hi, shape, info["dtype"]

    def slice(self, name, first=None, count=None):
        lo, hi, shape, kind = self.span(name, first, count)
        return self.read(lo, hi-lo), shape, kind
