"""Local text inference with demand-paged Gemma 4 weights."""
import argparse
from contextlib import nullcontext
import hashlib
import hmac
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from itertools import islice
import json
import math
import os
from tempfile import TemporaryDirectory
from pathlib import Path
import re
import sys
from threading import Lock
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from weight_cache import WeightCache, select_ranges
from weight_sources import DiskRanges, RamRanges
from moe_weights import BASE as MOE_BASE, ShardedWeights

REPO = "google/gemma-4-E4B-it"
REV = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
PREFIX = "model.language_model."
BASE_URL = f"https://huggingface.co/{REPO}/resolve/{REV}"
PINNED_HEADER_BYTES = 281048  # Length prefix plus JSON at the pinned revision.
MAX_PAGE = 64 * 1024**2
MAX_PREFETCH_BYTES = 640 * 1024**2


LIVE = bool(os.environ.get("IW_TELEMETRY"))
EVENT_LOCK = Lock()


def event(kind, **fields):
    if LIVE:
        with EVENT_LOCK:
            sys.stderr.write(json.dumps(dict(iw_event=kind, **fields)) + "\n")
            sys.stderr.flush()


def step(phase, detail=""):
    event("phase", phase=phase, detail=detail)


class Weights:
    def __init__(self, base_url=BASE_URL, progress=False, checkpoint=None):
        self.base_url = base_url.rstrip("/")
        self.progress = progress
        self.lock = Lock()
        self.bytes_read = 0
        self.requests = 0
        self.http_setup_s = 0.0
        self.http_body_s = 0.0
        self.disk = DiskRanges(Path(checkpoint) / "model.safetensors") if checkpoint is not None else None
        self.size = self.disk.size if self.disk else None
        self.local_cache = None
        self.ram_cache = None
        self.local_bytes = 0
        self.local_reads = 0
        self.local_fallbacks = 0
        self.web_inflight = self.web_received = 0
        self.web_last_event = float("-inf")
        if self.disk is None and self.base_url == BASE_URL:
            header = self.read(0, PINNED_HEADER_BYTES)
            length = int.from_bytes(header[:8], "little")
            if not 2 <= length or length + 8 != len(header):
                raise ValueError("Unexpected safetensors header size for the pinned revision")
            self.header = json.loads(header[8:])
        else:
            length = int.from_bytes(self.read(0, 8), "little")
            if not 2 <= length <= 32_000_000:
                raise ValueError("Invalid safetensors header size")
            self.header = json.loads(self.read(8, length))
        self.base = 8 + length

    def read(self, start, length):
        key = start, length
        if self.ram_cache is not None:
            raw = self.ram_cache.get(key)
            if raw is not None:
                return raw
        raw = self.read_source(start, length)
        if self.ram_cache is not None:
            self.ram_cache.put(key, raw)
        return raw

    def read_source(self, start, length):
        if self.disk is not None:
            raw = self.disk.read(start, length)
            with self.lock:
                self.local_bytes += length
                self.local_reads += 1
            return raw
        expected = None
        if self.local_cache is not None:
            expected = self.local_cache.expected(start, length)
            if expected is not None:
                raw = self.local_cache.get(start, length)
                if raw is not None:
                    with self.lock:
                        self.local_bytes += length
                        self.local_reads += 1
                    return raw
                with self.lock:
                    self.local_fallbacks += 1
        raw = self.read_web(start, length)
        if expected is not None and not hmac.compare_digest(hashlib.sha256(raw).hexdigest(), expected):
            raise ValueError(f"HTTP hash does not match manifest for cache block {start}-{length}")
        return raw

    def _traffic(self, *, delta=0, inflight=0, force=False):
        with self.lock:
            self.web_received += delta
            self.web_inflight += inflight
            now = time.perf_counter()
            if force or (inflight < 0 and self.web_inflight == 0) or now - self.web_last_event >= 0.25:
                self.web_last_event = now
                event("io", web_received_bytes=self.web_received, web_inflight=self.web_inflight,
                      range_requests=self.requests, local_checkpoint_bytes=self.local_bytes,
                      ram_hits=self.ram_cache.hits if self.ram_cache else 0)

    def read_web(self, start, length):
        if not LIVE:
            return self._read_web(start, length)
        self._traffic(inflight=1)
        try:
            return self._read_web(start, length)
        finally:
            self._traffic(inflight=-1)

    def _read_web(self, start, length):
        end = start + length - 1
        # Some CDNs key the cached redirect on the URL rather than Range.
        url = f"{self.base_url}/model.safetensors?r={start}"
        if (start == 0 and length != 8) or start >= getattr(self, "base", 2**63):
            url += f"-{end}"
        req = Request(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
        opened_at = time.perf_counter()
        for attempt in range(3):
            try:
                response = urlopen(req, timeout=40)
                break
            except (URLError, TimeoutError) as exc:
                if isinstance(exc, HTTPError):
                    exc.close()
                if attempt == 2 or (isinstance(exc, HTTPError) and exc.code not in (429, 500, 502, 503, 504)):
                    raise IOError(f"Cannot fetch checkpoint bytes {start}-{end}: {exc}") from exc
                time.sleep(2 ** attempt)
        with response:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if response.status != 206 or not match or tuple(map(int, match.groups()[:2])) != (start, end):
                raise IOError(f"Server did not honor byte range {start}-{end} (HTTP {response.status})")
            size = int(match[3])
            with self.lock:
                if end >= size or self.size not in (None, size):
                    raise IOError("Inconsistent checkpoint size")
                self.size = size
            reading_at = time.perf_counter()
            try:
                if LIVE:
                    data = bytearray(length)
                    view = memoryview(data)
                    offset = 0
                    # Keep the exact same bytes and bounds as the non-telemetry path,
                    # but surface bytes received while a big request is still open.
                    while offset < length:
                        amount = response.readinto1(view[offset:min(length, offset + 1024**2)])
                        if not amount:
                            break
                        offset += amount
                        self._traffic(delta=amount)
                    view.release()
                    if offset != length or response.read(1):
                        raise IOError(f"Incomplete or oversized checkpoint range {start}-{end}")
                else:
                    data = bytearray(response.read(length + 1))
            except (OSError, TimeoutError) as exc:
                raise IOError(f"Cannot read checkpoint bytes {start}-{end}: {exc}") from exc
        read_at = time.perf_counter()
        if len(data) != length:
            raise IOError(f"Incomplete checkpoint range {start}-{end}")
        with self.lock:
            old_mib = self.bytes_read // (256 * 1024**2)
            self.bytes_read += length
            self.requests += 1
            self.http_setup_s += reading_at - opened_at
            self.http_body_s += read_at - reading_at
            if self.progress and self.bytes_read // (256 * 1024**2) != old_mib:
                print(f"Progresso: {self.bytes_read / 1024**2:.0f} MiB via HTTP ({self.requests} pedidos)",
                      file=sys.stderr, flush=True)
        return data

    def span(self, name, first=None, count=None):
        info = self.header[PREFIX + name]
        shape = info["shape"]
        lo, hi = info["data_offsets"]
        width = {"BF16": 2, "F32": 4, "F16": 2}[info["dtype"]]
        if hi - lo != math.prod(shape) * width:
            raise ValueError(f"Invalid tensor length: {name}")
        if first is not None:
            if first < 0 or count <= 0 or first + count > shape[0]:
                raise ValueError(f"Invalid rows for {name}")
            stride = math.prod(shape[1:]) * width
            lo, hi = lo + first * stride, lo + (first + count) * stride
            shape = [count, *shape[1:]]
        if lo < 0 or self.size is None or self.base + hi > self.size:
            raise ValueError(f"Tensor extends outside checkpoint: {name}")
        return self.base + lo, self.base + hi, shape, info["dtype"]

    def slice(self, name, first=None, count=None):
        lo, hi, shape, kind = self.span(name, first, count)
        return self.read(lo, hi - lo), shape, kind


def embedding_ranges(weights, keys, indices, merge=False):
    """Plan sorted row reads, with at most 32 KiB gaps and 128 KiB per merged range."""
    for key in keys:
        lo, hi, _, _ = weights.span(key, 0, 1)
        row_bytes = hi - lo
        members = []
        for index in indices:
            if members and (not merge or (index - members[-1] - 1) * row_bytes > 32 * 1024
                            or (index - members[0] + 1) * row_bytes > 128 * 1024):
                yield key, members
                members = []
            members.append(index)
        if members:
            yield key, members


def load_startup(base_url, workers, progress=False, overlap=False, checkpoint=None, moe=False, trace=None, moe_http2=False, moe_fast_header=False):
    """Use local metadata in disk mode; no network or Hub cache is needed."""
    started = time.perf_counter()

    def header():
        begin = time.perf_counter()
        weights = (ShardedWeights(base_url, trace=trace, telemetry=event if LIVE else None, http2=moe_http2, fast_header=moe_fast_header)
                   if moe else Weights(base_url, progress=progress, checkpoint=checkpoint))
        return weights, time.perf_counter() - begin

    if checkpoint is not None:
        from transformers import AutoConfig, AutoTokenizer
        weights, header_s = header()
        begin = time.perf_counter()
        config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        return weights, config, tokenizer, dict(header_s=header_s,
            metadata_and_import_s=time.perf_counter() - begin, startup_s=time.perf_counter() - started)
    if not overlap:
        weights, header_s = header()

    metadata_start = time.perf_counter()
    from transformers import AutoConfig, AutoTokenizer
    files = ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
    project_tmp = Path(__file__).resolve().parent / ".tmp"
    project_tmp.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="metadata-", dir=project_tmp) as tmp, ThreadPoolExecutor(max_workers=workers) as pool:
        def download(filename):
            destination = Path(tmp, filename)
            with urlopen(f"{base_url.rstrip('/')}/{filename}", timeout=90) as response:
                content = response.read(64 * 1024**2 + 1)
            if len(content) > 64 * 1024**2:
                raise ValueError(f"Metadata file too large: {filename}")
            destination.write_bytes(content)

        if overlap:
            future = pool.submit(header)
        list(pool.map(download, files))
        config = AutoConfig.from_pretrained(tmp, local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(tmp, local_files_only=True)
        metadata_s = time.perf_counter() - metadata_start
        if overlap:
            weights, header_s = future.result()
    return weights, config, tokenizer, {
        "header_s": header_s,
        "metadata_and_import_s": metadata_s,
        "startup_s": time.perf_counter() - started,
    }


def build_model(config, weights, pool=None, workers=1, *, prefetch=False, prefetch_depth=1, page_bytes=MAX_PAGE, head_rows=8192,
                prefetch_bytes=MAX_PREFETCH_BYTES, embedding_mode="separate", prefetch_auxiliary=False, profile=None, cache_plan=None,
                device="cpu", attention="eager", moe_rolling=False, moe_head_bytes=0, head_pool=None, head_inflight=None):
    import torch
    from transformers import Gemma4ForCausalLM

    if (prefetch or prefetch_auxiliary) and pool is None:
        raise ValueError("Prefetch requires a worker pool")
    if profile is None:
        profile = {}
    profile.update(decoder_wait_s=0.0, decoder_compute_s=0.0,
                   prefetched_layers=0, prefetched_ready=0, prefetch_peak_bytes=0,
                   embedding_s=0.0, head_wait_s=0.0, head_compute_s=0.0,
                   auxiliary_wait_s=0.0, auxiliary_compute_s=0.0,
                   embedding_requests=0, embedding_bytes=0,
                   auxiliary_prefetched=0, auxiliary_prefetched_ready=0, auxiliary_prefetch_bytes=0,
                   auxiliary_prefetch_requests=0)
    pages = {}
    pending = {}
    auxiliary_pages = []

    def decode(raw, shape, kind, offset=0):
        dtype = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}[kind]
        return torch.frombuffer(raw, dtype=dtype, count=math.prod(shape), offset=offset).reshape(shape).to(torch.bfloat16)

    def tensor(key, first=None, count=None):
        return decode(*weights.slice(key, first, count))

    def fetch(start, end):
        return weights.read(start, end - start)

    def parallel(fn, jobs):
        # Do not queue the whole checkpoint; only this module or head window.
        return pool.map(fn, jobs) if pool else map(fn, jobs)

    target = torch.device(device)

    def place(value):
        return value.to(target) if target.type != "cpu" else value

    config._attn_implementation = attention

    class PagedGemma(Gemma4ForCausalLM):
        @property
        def device(self):
            # Inactive weights are meta tensors; generation state lives on the compute device.
            return target

        @property
        def dtype(self):
            return torch.bfloat16

    with torch.device("meta"):
        model = PagedGemma(config)
    model.model.rotary_emb = type(model.model.rotary_emb)(config, device=target)
    model.eval()

    def embedding_tensor(key, first, count):
        raw, shape, kind = weights.slice(key, first, count)
        return decode(raw, shape, kind), len(raw)

    def embedding(key, scale):
        def forward(ids):
            step("embeddings", key.removesuffix(".weight"))
            started = time.perf_counter()
            unique, inverse = ids.unique(return_inverse=True)
            indices = unique.tolist()
            rows = []
            for start in range(0, len(indices), workers):
                for value, byte_count in parallel(lambda i: embedding_tensor(key, i, 1), indices[start:start + workers]):
                    rows.append(value)
                    profile["embedding_bytes"] += byte_count
                    profile["embedding_requests"] += 1
            rows = place(torch.cat(rows))
            result = rows[inverse] * scale.to(device=target, dtype=rows.dtype)
            profile["embedding_s"] += time.perf_counter() - started
            return result
        return forward

    embed_names = ("embed_tokens", "embed_tokens_per_layer") if config.hidden_size_per_layer_input else ("embed_tokens",)
    for name in embed_names:
        module = getattr(model.model, name)
        module.forward = embedding(name + ".weight", torch.tensor(module.scalar_embed_scale))

    if embedding_mode != "separate" and len(embed_names) == 2:
        scales = {name + ".weight": torch.tensor(getattr(model.model, name).scalar_embed_scale)
                  for name in ("embed_tokens", "embed_tokens_per_layer")}

        def prepare_embeddings(_module, args, kwargs):
            ids = kwargs.get("input_ids")
            if ids is None or kwargs.get("inputs_embeds") is not None or kwargs.get("per_layer_inputs") is not None:
                return
            step("embeddings", "tokens and per-layer projection")
            started = time.perf_counter()
            unique, inverse = ids.unique(return_inverse=True)
            jobs = embedding_ranges(weights, scales, unique.tolist(), merge=embedding_mode == "merged")
            rows = {key: [] for key in scales}

            def fetch_rows(job):
                key, members = job
                first = members[0]
                block, byte_count = embedding_tensor(key, first, members[-1] - first + 1)
                return key, block[[index - first for index in members]], byte_count

            def collect(result):
                key, value, byte_count = result
                rows[key].append(value)
                profile["embedding_requests"] += 1
                profile["embedding_bytes"] += byte_count

            if pool is None:
                for result in map(fetch_rows, jobs):
                    collect(result)
            else:
                # Keep a rolling window of at most `workers` pending ranges.
                pending_rows = deque(pool.submit(fetch_rows, job) for job in islice(jobs, workers))
                for job in jobs:
                    collect(pending_rows.popleft().result())
                    pending_rows.append(pool.submit(fetch_rows, job))
                for future in pending_rows:
                    collect(future.result())

            embeds, per_layer = (place(torch.cat(rows[key]))[inverse] *
                                 scale.to(device=target, dtype=rows[key][0].dtype)
                                 for key, scale in scales.items())
            kwargs.update(input_ids=None, inputs_embeds=embeds, per_layer_inputs=per_layer.reshape(
                *ids.shape, config.num_hidden_layers, config.hidden_size_per_layer_input))
            profile["embedding_s"] += time.perf_counter() - started
            return args, kwargs

        model.model.register_forward_pre_hook(prepare_embeddings, with_kwargs=True)

    head_futures = {}
    head_started = False
    head_window = min(workers, head_inflight) if head_inflight is not None else workers
    def head_chunk(i):
        count = min(head_rows, config.vocab_size-i)
        if getattr(weights, "projection_ram_cache", None) is not None:
            lo, hi, shape, kind = weights.span("embed_tokens.weight", i, count)
            return decode(weights.read_projection(lo, hi-lo), shape, kind)
        return tensor("embed_tokens.weight", i, count)

    def start_head():
        nonlocal head_started
        if head_started or head_pool is None:
            return
        head_started = True
        budget = moe_head_bytes
        for row in range(0, config.vocab_size, head_rows):
            lo, hi, *_ = weights.span("embed_tokens.weight", row, min(head_rows, config.vocab_size-row))
            if hi-lo > budget:
                break
            budget -= hi-lo
            head_futures[row] = head_pool.submit(head_chunk, row)
        profile["moe_head_prefetch_payload_bytes"] = moe_head_bytes - budget

    def head(hidden):
        rows = config.vocab_size
        parts = []
        step = head_rows
        profile["moe_head_prefetch_ready"] = sum(f.done() and f.exception() is None for f in head_futures.values())

        profile["head_max_load_window"] = min(head_window, math.ceil(rows / step))
        for start in range(0, rows, step * head_window):
            offsets = range(start, min(rows, start + step * head_window), step)
            if head_futures:
                batch_futures = [head_futures.pop(i, None) or pool.submit(head_chunk, i) for i in offsets]
                results = (item.result() for item in batch_futures)
            else:
                results = iter(parallel(head_chunk, offsets))
            for row in offsets:
                detail = f"Block {row // step + 1}/{math.ceil(rows / step)}"
                event("phase", phase="logits_wait", detail=detail)
                started = time.perf_counter()
                value = next(results)
                received = time.perf_counter()
                event("phase", phase="head", detail=detail)
                parts.append(torch.nn.functional.linear(hidden, place(value)))
                profile["head_wait_s"] += received - started
                profile["head_compute_s"] += time.perf_counter() - received
        return torch.cat(parts, dim=-1)

    model.lm_head.forward = head

    if cache_plan is not None:
        for row in range(0, config.vocab_size, head_rows):
            start, end, *_ = weights.span("embed_tokens.weight", row, min(head_rows, config.vocab_size - row))
            cache_plan.append((start, end))

    def page(group, module, entries):
        ranges = []
        layer = re.fullmatch(r"layers\.(\d+)", group)
        next_group = f"layers.{int(layer[1]) + 1}" if layer else None
        phase = "decoder" if layer else "auxiliary"
        began_compute = None
        detail = f"Layer {int(layer[1])+1}/{config.num_hidden_layers}" if layer else group
        for lo, hi, shape, kind, entry in sorted(
            ((*weights.span(entry[3]), entry) for entry in entries), key=lambda item: item[0]
        ):
            if ranges and ranges[-1][1] == lo and hi - ranges[-1][0] <= page_bytes:
                start, _, members = ranges[-1]
                ranges[-1] = start, hi, members
            else:
                start, members = lo, []
                ranges.append((lo, hi, members))
            members.append((lo - start, shape, kind, entry))

        if layer and cache_plan is not None:
            cache_plan.extend((lo, hi) for lo, hi, _ in ranges)

        def submit(span):
            return pool.submit(fetch, *span[:2])

        if prefetch_auxiliary and not layer:
            auxiliary_pages.extend((lo, hi, group) for lo, hi, _ in ranges)
        if layer or prefetch_auxiliary:
            pages[group] = (sum(hi - lo for lo, hi, _ in ranges),
                            lambda: [submit(span) for span in ranges])

        def fill(first):
            queued = sum(pages[key][0] for key in pending)
            for index in range(first, first + prefetch_depth):
                key = f"layers.{index}"
                if key in pending:
                    continue
                if key not in pages:
                    break
                size, schedule = pages[key]
                if queued + size > prefetch_bytes:
                    break
                pending[key] = schedule()
                queued += size
            profile["prefetch_peak_bytes"] = max(profile["prefetch_peak_bytes"], queued)

        def load(*_):
            nonlocal began_compute
            step("weights", detail)
            if layer and head_pool is not None and int(layer[1]) == config.num_hidden_layers // 3:
                start_head()
            if prefetch and layer and prefetch_depth > 1:
                fill(int(layer[1]))
            upcoming = pending.pop(group, None)
            if upcoming is not None:
                key = "prefetched_layers" if layer else "auxiliary_prefetched"
                profile[key] += 1
                if all(f.done() and f.exception() is None for f in upcoming):
                    ready = "prefetched_ready" if layer else "auxiliary_prefetched_ready"
                    profile[ready] += 1
            try:
                for start in range(0, len(ranges), workers):
                    window = ranges[start:start + workers]
                    if upcoming is not None:
                        futures = upcoming[start:start + workers]
                        if layer:
                            results = (future.result() for future in futures)
                        else:
                            results = (future.result().pop(span[0]) for future, span in zip(futures, window))
                    else:
                        results = parallel(lambda span: fetch(*span[:2]), window)
                    for _, _, members in window:
                        waiting = time.perf_counter()
                        raw = next(results)
                        profile[f"{phase}_wait_s"] += time.perf_counter() - waiting
                        for offset, shape, kind, (owner, name, original, key) in members:
                            value = place(decode(raw, shape, kind, offset))
                            if value.shape != original.shape:
                                raise ValueError(f"Shape mismatch: {key}")
                            if isinstance(original, torch.nn.Parameter):
                                value = torch.nn.Parameter(value, requires_grad=False)
                            setattr(owner, name, value)
                if prefetch and next_group in pages:
                    fill(int(layer[1]) + 1)
                step("layer" if layer else "aux", detail)
                began_compute = time.perf_counter()
            except Exception:
                release()
                raise

        def release(*_):
            nonlocal began_compute
            if began_compute is not None:
                profile[f"{phase}_compute_s"] += time.perf_counter() - began_compute
                began_compute = None
            for owner, name, original, _key in entries:
                setattr(owner, name, original)

        module.register_forward_pre_hook(load)
        module.register_forward_hook(release, always_call=True)

    groups = {}
    for key in model.model.state_dict():
        if key in ("embed_tokens.weight", "embed_tokens_per_layer.weight"):
            continue
        if config.enable_moe_block and ".experts." in key:
            continue
        path, name = key.rsplit(".", 1)
        owner = model.model.get_submodule(path)
        group = ".".join(path.split(".")[:2]) if path.startswith("layers.") else path
        if path.startswith("layers.") and path.endswith((".self_attn.k_norm", ".self_attn.k_proj", ".self_attn.v_proj")):
            if model.model.get_submodule(group).self_attn.is_kv_shared_layer:
                continue
        if PREFIX + key not in weights.header:
            raise KeyError(f"Missing checkpoint weight: {key}")
        groups.setdefault(group, []).append((owner, name, getattr(owner, name), key))
    for group, entries in groups.items():
        page(group, model.model.get_submodule(group), entries)
    if config.enable_moe_block:
        record = getattr(weights, "record", lambda *a, **k: None)
        profile.update(moe_passes=0, moe_unique_experts=0, moe_expert_bytes=0,
                       moe_expert_wait_s=0.0, moe_expert_compute_s=0.0)
        expert_keys = ("gate_up_proj", "down_proj")
        read_expert = getattr(weights, "read_expert", weights.read)

        def routed_forward(layer_number, expert_module):
            prefix = f"layers.{layer_number}.experts."
            names = tuple(prefix + key for key in expert_keys)
            for name in names:
                if PREFIX + name not in weights.header:
                    raise KeyError(f"Missing expert tensor: {name}")

            def forward(hidden, ids, gates):
                started_moe = time.perf_counter()
                result = torch.zeros_like(hidden)
                expert_ids = ids.unique(sorted=True).tolist()
                if any(idx < 0 or idx >= config.num_experts for idx in expert_ids):
                    raise ValueError("Router emitted an invalid expert index")
                ranges = []
                expert_bytes = 0
                for idx in expert_ids:
                    for proj, name in enumerate(names):
                        lo, hi, shp, typ = weights.span(name, idx, 1)
                        ranges.append((idx, proj, lo, hi, shp, typ))
                        expert_bytes += hi-lo
                record("route", layer=layer_number+1, tokens=ids.shape[0], top_k=ids.shape[1],
                       expert_ids=expert_ids, selected_ids_by_token=ids.tolist(),
                       selected_expert_bytes=expert_bytes,
                       ranges=[dict(expert=idx, projection=expert_keys[proj], virtual_start=lo,
                                    bytes=hi-lo) for idx, proj, lo, hi, _, _ in ranges])
                detail = f"Layer {layer_number+1}/{config.num_hidden_layers} · {len(expert_ids)}/{config.num_experts} experts"
                step("weights", detail)
                # Keep one bounded window of selected weights. Iterate in the
                # original increasing expert ID order for parity in BF16.
                def expert_page(job):
                    _, _, lo, hi, shape, kind = job
                    return decode(read_expert(lo, hi-lo), shape, kind).squeeze(0)
                wait_s = compute_s = 0.0
                def scheduled_pages():
                    # No barriers between waves: keep up to two tasks per
                    # worker queued, but consume in BF16 reference order.
                    jobs = iter(ranges)
                    ready = deque(pool.submit(expert_page, j) for j in islice(jobs, workers*2))
                    while ready:
                        value = ready.popleft().result()
                        extra = next(jobs, None)
                        if extra is not None:
                            ready.append(pool.submit(expert_page, extra))
                        yield value

                def scheduled_experts():
                    if moe_rolling and pool is not None:
                        pages = scheduled_pages()
                        yield from ((idx, pages) for idx in expert_ids)
                        return
                    window = max(1, workers//2)
                    for start in range(0, len(expert_ids), window):
                        stop = min(len(expert_ids), start + window)
                        pages = iter(parallel(expert_page, ranges[2*start:2*stop]))
                        yield from ((idx, pages) for idx in expert_ids[start:stop])

                for idx, result_pages in scheduled_experts():
                    begin_wait = time.perf_counter()
                    up = place(next(result_pages))
                    down = place(next(result_pages))
                    begin_compute = time.perf_counter()
                    wait_s += begin_compute-begin_wait
                    top_pos, token_pos = torch.where((ids == idx).T)
                    gate, value = torch.nn.functional.linear(hidden[token_pos], up).chunk(2, dim=-1)
                    value = torch.nn.functional.linear(expert_module.act_fn(gate)*value, down)
                    value = value*gates[token_pos, top_pos, None]
                    result.index_add_(0, token_pos, value.to(result.dtype))
                    compute_s += time.perf_counter()-begin_compute
                profile["moe_passes"] += 1
                profile["moe_unique_experts"] += len(expert_ids)
                profile["moe_expert_bytes"] += expert_bytes
                profile["moe_expert_wait_s"] += wait_s
                profile["moe_expert_compute_s"] += compute_s
                record("experts_done", layer=layer_number+1, expert_count=len(expert_ids),
                       expert_bytes=expert_bytes, wait_s=wait_s, compute_s=compute_s,
                       wall_s=time.perf_counter()-started_moe)
                return result
            return forward

        for number, layer in enumerate(model.model.layers):
            layer.experts.forward = routed_forward(number, layer.experts)

    if prefetch_auxiliary:
        auxiliary_pages.sort()

        def fetch_auxiliary(start, end, members):
            raw = memoryview(fetch(start, end))
            largest = max(members, key=lambda member: member[1] - member[0])
            pieces = {}
            for member in members:
                lo, hi, _ = member
                view = raw[lo - start:hi - start]
                # Small tensors that survive past projection must not pin the large buffer.
                pieces[lo] = view if member == largest else bytearray(view)
            return pieces

        def start_auxiliary(*_):
            queued = 0
            limit = min(prefetch_bytes, 64 * 1024**2)
            merged = []
            sizes = {group: size for group, (size, _) in pages.items()
                     if not group.startswith("layers.")}
            selected = set()
            for _, _, group in auxiliary_pages:
                if group not in selected and queued + sizes[group] <= limit:
                    selected.add(group)
                    queued += sizes[group]
            for member in auxiliary_pages:
                lo, hi, group = member
                if group not in selected:
                    continue
                if merged and merged[-1][1] == lo:
                    start, _, members = merged.pop()
                    members.append(member)
                    merged.append((start, hi, members))
                else:
                    merged.append((lo, hi, [member]))
            for start, end, members in merged:
                future = pool.submit(fetch_auxiliary, start, end, members)
                for _, _, group in members:
                    pending.setdefault(group, []).append(future)
            profile["auxiliary_prefetch_requests"] += len(merged)
            profile["auxiliary_prefetch_bytes"] = max(profile["auxiliary_prefetch_bytes"], queued)
            profile["prefetch_peak_bytes"] = max(profile["prefetch_peak_bytes"], queued)

        def clear_auxiliary(*_):
            for _, _, group in auxiliary_pages:
                for future in pending.pop(group, ()):
                    future.cancel()

        # Start before either embedding table and share the same HTTP workers.
        model.model.register_forward_pre_hook(start_auxiliary, prepend=True)
        model.model.register_forward_hook(clear_auxiliary, always_call=True)
    return model


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["probe", "warm", "generate"])
    cli.add_argument("--row", type=int, default=2)
    cli.add_argument("--prompt", default="What is two plus two?")
    cli.add_argument("--max-new-tokens", type=int, default=1)
    cli.add_argument("--base-url", default=BASE_URL, help="Static HTTP directory for the same checkpoint")
    cli.add_argument("--moe", action="store_true", help="Use the official Gemma 4 26B A4B sharded checkpoint")
    cli.add_argument("--moe-http2", action="store_true", help="Reuse pooled HTTP/2 connections (requires httpx[http2])")
    cli.add_argument("--moe-fast-header", action="store_true", help="Fetch both verified pinned headers in parallel")
    cli.add_argument("--moe-rolling", action="store_true", help="Pipeline selected expert reads across worker waves")
    cli.add_argument("--moe-head-prefetch-mib", type=int, choices=(0, 384, 768, 1152), default=0,
                     help="Optional bounded output-projection lookahead in host RAM")
    cli.add_argument("--moe-head-inflight", type=int, choices=range(1, 17),
                     help="Limit demand-read output-projection pages (lookahead has a separate budget)")
    cli.add_argument("--trace-jsonl", help="MoE: new file for raw HTTP and routing records")
    cli.add_argument("--raw-prompt", action="store_true", help="Tokenize text directly without a chat template")
    cli.add_argument("--checkpoint", type=Path, help="Read model.safetensors and metadata from this directory (offline)")
    cli.add_argument("--ram-cache-mib", type=int, default=0, help="Keep up to this many MiB of exact pages in RAM")
    cli.add_argument("--moe-common-cache-mib", type=int, default=0,
                     help="Reserve this much RAM for shared MoE weights; --ram-cache-mib then caches experts only")
    cli.add_argument("--device", default="cpu", help="Compute device: cpu, cuda, or cuda:N")
    cli.add_argument("--attention", choices=("eager", "sdpa"), default="eager")
    cli.add_argument("--threads", type=int, help="PyTorch CPU intra-op threads")
    cli.add_argument("--http-workers", type=int, choices=range(1, 17), default=4)
    cli.add_argument("--progress", action="store_true")
    cli.add_argument("--stream", action="store_true", help="Print generated text as it becomes available")
    cli.add_argument("--cache-dir", help="Explicit directory for the optional hybrid weight cache")
    cli.add_argument("--cache-mib", type=float, default=4430,
                     help="Maximum MiB of weight payload written by warm (default: 4430)")
    cli.add_argument("--prefetch-next-layer", action="store_true",
                     help="Read upcoming decoder weights within a bounded lookahead")
    cli.add_argument("--prefetch-depth", type=int, choices=range(1, 7), default=1,
                     help="Maximum number of queued decoder layers when prefetch is enabled")
    cli.add_argument("--decoder-page-mib", type=int, choices=(64, 128, 192), default=64,
                     help="Maximum size when merging adjacent decoder tensor reads")
    cli.add_argument("--head-page-rows", type=int, choices=(8192, 16384), default=8192,
                     help="Number of vocabulary rows in each output projection request")
    cli.add_argument("--prefetch-mib", type=int, choices=(640, 1152), default=640,
                     help="Maximum checkpoint payload in queued decoder pages")
    cli.add_argument("--overlap-startup", action="store_true",
                     help="Fetch the safetensors header alongside tokenizer metadata")
    cli.add_argument("--embedding-mode", choices=("separate", "shared", "merged"), default="separate",
                     help="Schedule the two embedding tables independently, together, or together with small gaps")
    cli.add_argument("--prefetch-auxiliary", action="store_true",
                     help="Read auxiliary text weights alongside embeddings, within the prefetch budget")
    args = cli.parse_args()
    if args.moe:
        if args.checkpoint is not None or args.cache_dir or args.action == "warm":
            cli.error("MoE currently supports web reads and the optional RAM cache only")
        if args.base_url == BASE_URL:
            args.base_url = MOE_BASE
    elif args.trace_jsonl or args.moe_http2 or args.moe_fast_header or args.moe_rolling or args.moe_head_prefetch_mib or args.moe_common_cache_mib or args.moe_head_inflight:
        cli.error("MoE paging options require --moe")
    if args.moe_fast_header and args.base_url != MOE_BASE:
        cli.error("--moe-fast-header requires the pinned official checkpoint")
    if args.action == "warm" and (not args.cache_dir or not math.isfinite(args.cache_mib) or args.cache_mib * 1024**2 < 1):
        cli.error("warm requires --cache-dir and a positive --cache-mib")
    if args.action != "generate" and (args.ram_cache_mib or args.device != "cpu" or args.threads):
        cli.error("RAM and compute options are for generate")
    if args.action == "probe" and args.cache_dir:
        cli.error("probe does not use a hybrid cache")
    if args.checkpoint is not None and (args.cache_dir or args.base_url != BASE_URL):
        cli.error("--checkpoint is offline; don't combine it with an HTTP URL or a hybrid cache")
    if min(args.ram_cache_mib, args.moe_common_cache_mib) < 0 or args.threads is not None and args.threads < 1:
        cli.error("invalid RAM cache or thread count")
    if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", args.device):
        cli.error("device must be cpu, cuda or cuda:N")
    if args.max_new_tokens < 1:
        cli.error("--max-new-tokens must be positive")
    if (args.moe_common_cache_mib or args.moe_head_inflight) and args.action != "generate":
        cli.error("MoE RAM and output-projection options require generate")
    started = time.perf_counter()
    if args.action == "probe":
        w = (ShardedWeights(args.base_url, trace=args.trace_jsonl, telemetry=event if LIVE else None, http2=args.moe_http2, fast_header=args.moe_fast_header)
             if args.moe else Weights(args.base_url, progress=args.progress, checkpoint=args.checkpoint))
        data, shape, dtype = w.slice("embed_tokens.weight", args.row, 1)
        print(json.dumps(dict(row=args.row, shape=shape, dtype=dtype, sha256=hashlib.sha256(data).hexdigest())))
    else:
        import torch
        device = torch.device(args.device)
        if device.type == "cuda":
            if not torch.cuda.is_available() or device.index is not None and device.index >= torch.cuda.device_count():
                raise ValueError(f"{device} is unavailable; use the CPU or install PyTorch with your GPU backend")
            with torch.cuda.device(device):
                if not torch.cuda.is_bf16_supported():
                    raise ValueError(f"{device} does not support the BF16 precision required for this experiment")
                torch.cuda.reset_peak_memory_stats(device)
        if args.threads:
            torch.set_num_threads(args.threads)
        step("metadata")
        w, cfg, tokenizer, startup = load_startup(
            args.base_url, args.http_workers, args.progress, args.overlap_startup, checkpoint=args.checkpoint,
            moe=args.moe, trace=args.trace_jsonl, moe_http2=args.moe_http2, moe_fast_header=args.moe_fast_header)
        if args.action == "warm":
            step("warm")
            ranges = []
            with ThreadPoolExecutor(max_workers=args.http_workers) as pool, torch.inference_mode():
                build_model(cfg.text_config, w, page_bytes=args.decoder_page_mib * 1024**2,
                            head_rows=args.head_page_rows, cache_plan=ranges)
                selected = select_ranges(ranges, int(args.cache_mib * 1024**2))
                cache = WeightCache(args.cache_dir, w, create=True)
                result = cache.prepare(selected, w.read_web, pool, args.http_workers)
            print(json.dumps(dict(cache_mib=args.cache_mib, **result)), flush=True)
            return
        if args.cache_dir:
            w.local_cache = WeightCache(args.cache_dir, w)
        if args.ram_cache_mib:
            w.ram_cache = RamRanges(args.ram_cache_mib * 1024**2)
        if args.moe_common_cache_mib:
            w.common_ram_cache = RamRanges(args.moe_common_cache_mib * 1024**2)
        caches = [c for c in (w.ram_cache, getattr(w, "common_ram_cache", None)) if c is not None]
        step("tokenize")
        tokenize_started = time.perf_counter()
        if args.raw_prompt:
            ids = tokenizer(args.prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
            if not ids.numel():
                raise ValueError("Raw input must contain at least one token")
        else:
            ids = tokenizer.apply_chat_template([{"role": "user", "content": args.prompt}],
                                                add_generation_prompt=True, tokenize=True,
                                                return_tensors="pt", return_dict=False)
        ids = ids.to(device)
        if args.moe:
            w.record("prompt", token_ids=ids.tolist(), raw=args.raw_prompt)
        startup["tokenization_s"] = time.perf_counter() - tokenize_started
        if args.stream:
            from transformers import TextStreamer
            text_streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        else:
            text_streamer = None

        class TokenTiming:
            def __init__(self):
                self.last = None
                self.calls = 0
                self.samples = []
                self.bytes = 0
                self.requests = 0
                self.hit_bytes = 0

            def put(self, tokens):
                # Transformers sends the prompt first, then one token per call.
                if self.calls:
                    now = time.perf_counter()
                    hit_bytes = sum(c.hit_bytes for c in caches)
                    sample = dict(generated_tokens=self.calls, token_id=int(tokens.flatten()[0]),
                                  from_start_s=now-started,
                                  interval_s=None if self.last is None else now-self.last,
                                  checkpoint_bytes=w.bytes_read, range_requests=w.requests,
                                  http_interval_bytes=w.bytes_read-self.bytes,
                                  http_interval_requests=w.requests-self.requests,
                                  ram_hit_interval_bytes=hit_bytes-self.hit_bytes)
                    self.samples.append(sample)
                    self.last, self.bytes, self.requests, self.hit_bytes = now, w.bytes_read, w.requests, hit_bytes
                    ttft = self.samples[0]["from_start_s"]
                    if args.moe:
                        w.record("token", **sample)
                    event("token", **sample, ttft_s=ttft,
                          live_tokens_s=(self.calls-1)/max(sample["from_start_s"]-ttft, 1e-6),
                          local_checkpoint_bytes=w.local_bytes,
                          ram_hits=sum(c.hits for c in caches),
                          peak_vram_bytes=torch.cuda.max_memory_allocated(device)
                          if device.type == "cuda" else 0)
                self.calls += 1
                if text_streamer:
                    text_streamer.put(tokens)

            def end(self):
                if text_streamer:
                    text_streamer.end()

        timing = TokenTiming()
        model_started = time.perf_counter()
        profile = {}
        step("build")
        head_context = ThreadPoolExecutor(max_workers=2) if args.moe_head_prefetch_mib else nullcontext()
        with ThreadPoolExecutor(max_workers=args.http_workers) as pool, head_context as head_pool, torch.inference_mode():
            model = build_model(cfg.text_config, w, pool, args.http_workers,
                                prefetch=args.prefetch_next_layer, prefetch_depth=args.prefetch_depth,
                                page_bytes=args.decoder_page_mib * 1024**2, head_rows=args.head_page_rows,
                                prefetch_bytes=args.prefetch_mib * 1024**2, embedding_mode=args.embedding_mode, prefetch_auxiliary=args.prefetch_auxiliary,
                                profile=profile, device=device, attention=args.attention, moe_rolling=args.moe_rolling,
                                moe_head_bytes=args.moe_head_prefetch_mib*1024**2, head_pool=head_pool,
                                head_inflight=args.moe_head_inflight)
            generation_started = time.perf_counter()
            event("prefill")
            if args.progress:
                print("Generating with on-demand weight reads…", file=sys.stderr, flush=True)
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                 max_new_tokens=args.max_new_tokens, do_sample=False, streamer=timing,
                                 eos_token_id=cfg.eos_token_id, pad_token_id=tokenizer.pad_token_id)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        count = out.shape[1] - ids.shape[1]
        if sys.platform == "win32":
            import psutil
            peak = psutil.Process().memory_info().peak_wset
        else:
            import resource
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sys.platform != "darwin":
                peak *= 1024
        generated = out[0, ids.shape[1]:].tolist()
        if not timing.samples or len(timing.samples) != count:
            raise RuntimeError("Generation did not emit the expected token samples")
        ttft = timing.samples[0]["from_start_s"]
        decode_s = timing.samples[-1]["from_start_s"] - ttft
        decode = dict(ttft_s=ttft, decode_s=decode_s,
                      decode_tokens_s=(count-1)/decode_s if decode_s > 0 else None,
                      inter_token_s=[sample["interval_s"] for sample in timing.samples[1:]])
        common = getattr(w, "common_ram_cache", None)
        ram_stats = dict(ram_cache_bytes=sum(c.resident for c in caches),
                         ram_hit_bytes=sum(c.hit_bytes for c in caches),
                         ram_hits=sum(c.hits for c in caches),
                         common_ram_cache_bytes=common.resident if common else 0,
                         common_ram_hit_bytes=common.hit_bytes if common else 0)
        if args.moe:
            w.record("complete", generated_token_ids=generated, elapsed_s_total=elapsed,
                     peak_rss_bytes=peak, checkpoint_bytes=w.checkpoint_bytes,
                     http_bytes=w.bytes_read, requests=w.requests, **decode, **ram_stats, **profile)
        print(json.dumps(dict(token_ids=generated, **decode,
                              end_to_end_tokens_s=count/elapsed, peak_rss_bytes=peak,
                              peak_vram_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                              device=str(device), attention=args.attention,
                              weight_source="disk" if w.disk else "hybrid" if args.cache_dir else "web",
                              **ram_stats,
                              checkpoint_bytes=w.bytes_read, range_requests=w.requests,
                              local_checkpoint_bytes=w.local_bytes, local_range_reads=w.local_reads,
                              local_cache_fallbacks=w.local_fallbacks,
                              prefetch=args.prefetch_next_layer, prefetch_depth=args.prefetch_depth, decoder_page_mib=args.decoder_page_mib,
                              head_page_rows=args.head_page_rows, prefetch_mib=args.prefetch_mib,
                              overlap_startup=args.overlap_startup, embedding_mode=args.embedding_mode,
                              prefetch_auxiliary=args.prefetch_auxiliary,
                              model_build_s=generation_started-model_started, **startup,
                              http_setup_worker_s=w.http_setup_s, http_body_worker_s=w.http_body_s,
                              **profile)), file=sys.stderr)
        if not args.stream:
            print(tokenizer.decode(generated, skip_special_tokens=True), flush=True)
    print(f"{w.bytes_read} checkpoint bytes in {w.requests} range reads", file=sys.stderr)
    if args.moe:
        w.close()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
        sys.exit(f"internet-weight: {exc}")
