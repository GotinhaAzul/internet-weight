"""Replay bounded decoder intervals without running the model."""
import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from engine import PREFIX, Weights


def plan(weights, layers, page_mib):
    spans = []
    cap = page_mib * 1024**2
    for layer in range(layers):
        prefix = f"layers.{layer}."
        merged = []
        for lo, hi in sorted(weights.span(key.removeprefix(PREFIX))[:2]
                             for key in weights.header if key.startswith(PREFIX + prefix)):
            if merged and merged[-1][1] == lo and hi - merged[-1][0] <= cap:
                merged[-1] = (merged[-1][0], hi)
            else:
                merged.append((lo, hi))
        spans.extend(merged)
    return spans


def main():
    weights = Weights()
    for page_mib in (128, 192):
        spans = plan(weights, 6, page_mib)
        payload = sum(hi - lo for lo, hi in spans)
        assert payload == 1_143_108_620, payload

        def fetch(span):
            lo, hi = span
            return len(weights.read(lo, hi-lo))

        started = perf_counter()
        with ThreadPoolExecutor(max_workers=8) as pool:
            received = sum(pool.map(fetch, spans))
        elapsed = perf_counter() - started
        print(json.dumps(dict(page_mib=page_mib, requests=len(spans), bytes=received, seconds=elapsed,
                              effective_mib_s=received/1024**2/elapsed)), flush=True)


if __name__ == "__main__":
    main()
