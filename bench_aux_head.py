"""Replay only the official text auxiliary or output projection byte ranges."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import islice
import json
from time import perf_counter

from engine import Weights

AUXILIARY = ("per_layer_model_projection.weight", "per_layer_projection_norm.weight", "norm.weight")


def auxiliary(weights, workers):
    spans = sorted(weights.span(key)[:2] for key in AUXILIARY)
    print(json.dumps({"auxiliary_spans": spans}), flush=True)
    merged = []
    for lo, hi in spans:
        if merged and lo - merged[-1][1] <= 32 * 1024 and hi - merged[-1][0] <= 64 * 1024**2:
            start, _, members = merged.pop()
            merged.append((start, hi, members + [(lo, hi)]))
        else:
            merged.append((lo, hi, [(lo, hi)]))
    exact = [(lo, hi, [(lo, hi)]) for lo, hi in spans]
    expected = None
    for variant in ("serial", "parallel", "merged", "merged", "parallel", "serial"):
        def fetch(group):
            start, end, members = group
            raw = weights.read(start, end - start)
            view = memoryview(raw)
            return [hashlib.sha256(view[lo-start:hi-start]).hexdigest() for lo, hi in members]

        setup, body = weights.http_setup_s, weights.http_body_s
        started = perf_counter()
        groups = merged if variant == "merged" else exact
        with ThreadPoolExecutor(max_workers=workers) as pool:
            batches = map(fetch, groups) if variant == "serial" else pool.map(fetch, groups)
            result = [checksum for checksums in batches for checksum in checksums]
        if expected is None:
            expected = result
        assert result == expected, variant
        print(json.dumps(dict(variant=variant, wall_s=perf_counter() - started, requests=len(groups),
                              bytes=sum(hi-lo for lo, hi, _ in groups),
                              setup_worker_s=weights.http_setup_s-setup,
                              body_worker_s=weights.http_body_s-body)), flush=True)


def head(weights, workers, reverse=False):
    _, _, shape, _ = weights.span("embed_tokens.weight")
    step = 16384
    spans = [weights.span("embed_tokens.weight", first, min(step, shape[0]-first))[:2]
             for first in range(0, shape[0], step)]

    def fetch(span):
        lo, hi = span
        return len(weights.read(lo, hi - lo))

    order = ("windows", "rolling")
    for variant in reversed(order) if reverse else order:
        setup, body = weights.http_setup_s, weights.http_body_s
        started = perf_counter()
        payload = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            if variant == "windows":
                for first in range(0, len(spans), workers):
                    payload += sum(pool.map(fetch, spans[first:first + workers]))
            else:
                jobs = iter(spans)
                pending = deque(pool.submit(fetch, span) for span in islice(jobs, workers))
                for span in jobs:
                    payload += pending.popleft().result()
                    pending.append(pool.submit(fetch, span))
                payload += sum(future.result() for future in pending)
        elapsed = perf_counter() - started
        print(json.dumps(dict(variant=variant, wall_s=elapsed, requests=len(spans), bytes=payload,
                              effective_mib_s=payload/1024**2/elapsed,
                              setup_worker_s=weights.http_setup_s-setup,
                              body_worker_s=weights.http_body_s-body)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("auxiliary", "head"))
    parser.add_argument("--reverse", action="store_true", help="Reverse the head replay order")
    args = parser.parse_args()
    weights = Weights()
    if args.phase == "head":
        head(weights, 8, reverse=args.reverse)
    else:
        auxiliary(weights, 8)


if __name__ == "__main__":
    main()
