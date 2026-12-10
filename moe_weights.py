"""Strict byte-range access to HF sharded safetensors with optional JSONL evidence."""
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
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

# Sizes and JSON digests of both immutable safetensors headers at REV.
PINNED_HEADERS = {
    "model-00001-of-00002.safetensors": (129808, 49907246508, "48087ee1de3c7c90b0081ce4698fc27306b76251f231d9f7c5c7ec05298ce911"),
    "model-00002-of-00002.safetensors": (7696, 1704763408, "4d5c4cf44a75d3d2b709a2a14a2e01288d9f6731b3328538654f6836882b5423"),
}


class ShardedWeights:
    def __init__(self, base_url, trace=None, telemetry=None, http2=False, fast_header=False):
        self.base_url = base_url.rstrip("/")
        self.lock = Lock()
        self.bytes_read = self.requests = self.http_setup_s = self.http_body_s = 0
        self.local_bytes = self.local_reads = self.local_fallbacks = 0
        self.disk = self.local_cache = self.ram_cache = None
        self.common_ram_cache = self.projection_ram_cache = None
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
        if fast_header and self.base_url == BASE:
            self.index_stats = {}
            self.shards = sorted(PINNED_HEADERS)
            def load(shard):
                count, expected_size, expected_hash = PINNED_HEADERS[shard]
                size, endpoint, data = self._bootstrap(shard, count)
                payload = data[8:]
                if (size != expected_size or int.from_bytes(data[:8], "little") != len(payload)
                        or hashlib.sha256(payload).hexdigest() != expected_hash):
                    raise ValueError(f"Pinned safetensors header verification failed: {shard}")
                return size, endpoint, payload
            with ThreadPoolExecutor(max_workers=2) as pool:
                for i, (size, endpoint, header) in enumerate(pool.map(load, self.shards)):
                    shard = self.shards[i]
                    self.handles[shard] = [size, endpoint]
                    self.record("header", shard=shard, bytes=len(header)+8, object_bytes=size,
                                sha256=hashlib.sha256(header).hexdigest(), pinned=True)
                    for name, info in json.loads(header).items():
                        if name.startswith(PREFIX):
                            if name in self.header:
                                raise ValueError(f"Duplicate weight: {name}")
                            self.header[name] = dict(info, shard=i, header_size=len(header)+8)
        else:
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

    def _signed(self, shard, start, end, timeout=60):
        url = self.base_url + f"/{shard}?iw_range={start}-{end}"
        req = Request(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
        return urlopen(req, timeout=timeout)

    @contextmanager
    def _response(self, shard, start, end, direct=None, timeout=60):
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
                                    "Accept-Encoding": "identity"}, timeout=timeout) as res:
                yield (res.status_code, res.headers, str(res.url), res.http_version,
                       res.iter_raw(chunk_size=1024**2))
        else:
            response = (urlopen(Request(direct, headers={"Range": f"bytes={start}-{end}",
                                "Accept-Encoding": "identity"}), timeout=timeout) if direct else
                                self._signed(shard, start, end, timeout))
            with response as res:
                yield res.status, res.headers, res.geturl(), f"HTTP/{res.version//10}.{res.version%10}", iter(
                    lambda: res.read1(1024**2), b"")

    def close(self):
        for client in self.clients:
            client.close()
        if self.trace is not None:
            self.trace.close()

    def _bootstrap(self, shard, count=8):
        last = None
        for attempt in range(3):
            try:
                began = time.perf_counter()
                with self._response(shard, 0, count-1) as (status, headers, endpoint, version, chunks):
                    value = headers.get("Content-Range", "")
                    m = re.fullmatch(rf"bytes 0-{count-1}/(\d+)", value)
                    if status != 206 or m is None or not count <= int(m[1]) < BLOCK:
                        raise ValueError(f"Origin has no exact byte ranges for {shard} (HTTP {status})")
                    body = bytearray()
                    for chunk in chunks:
                        if len(chunk) > count - len(body):
                            raise ValueError(f"Oversized bootstrap for {shard}")
                        body.extend(chunk)
                    if len(body) != count:
                        raise ValueError(f"Incomplete bootstrap for {shard}")
                    # Reuse the HF/Xet signed endpoint in memory; never log it.
                    original = urlsplit(self.base_url)
                    redirect = urlsplit(endpoint)
                    if original.hostname != "huggingface.co" or redirect.scheme != "https" or redirect.hostname == original.hostname:
                        endpoint = None
                    with self.lock:
                        self.bytes_read += count
                        self.received += count
                        self.requests += 1
                        self._record_locked("http", shard=shard, start=0, end=count-1, bytes=count,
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
                           ram_hits=sum(c.hits for c in (self.ram_cache, self.common_ram_cache, self.projection_ram_cache) if c is not None))

    def _range(self, shard, start, length, *, projection=False):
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
                    # Projection pages are cold once; refresh the signed URL
                    # immediately if a cached CDN connection fails.
                    direct = endpoint if n < (1 if projection else 2) else None
                    timeout = 25 if projection and n == 0 else 60
                    with self._response(shard, start, end, direct, timeout=timeout) as (status, headers, _, version, chunks):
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

    def read_projection(self, start, length):
        return self._read_cached(start, length, self.projection_ram_cache, projection=True)

    def read_expert(self, start, length):
        return self._read_cached(start, length, self.ram_cache, expert=True)

    def read(self, start, length):
        cache = self.common_ram_cache if self.common_ram_cache is not None else self.ram_cache
        return self._read_cached(start, length, cache)

    def _read_cached(self, start, length, cache, *, expert=False, projection=False):
        i, offset = divmod(start, BLOCK)
        key = start, length
        if cache is not None:
            raw = cache.get(key)
            if raw is not None:
                if expert and self.trace is not None:
                    self.record("expert_ram_hit", shard=self.shards[i], start=offset, bytes=length)
                return raw
        raw = self._range(self.shards[i], offset, length, projection=projection)
        if cache is not None:
            cache.put(key, raw)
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
