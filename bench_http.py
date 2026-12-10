"""Measure HTTP setup and payload throughput on official BF16 weight ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from time import perf_counter

from engine import Weights


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, choices=range(1, 9), nargs="+", default=[1, 4, 8])
    cli.add_argument("--mib", type=int, choices=[4, 16, 40], default=16)
    args = cli.parse_args()
    started = perf_counter()
    weights = Weights()
    print(json.dumps({"header_s": perf_counter() - started, "header_bytes": weights.bytes_read}),
          flush=True)
    lo, hi, _, _ = weights.span("embed_tokens.weight")
    size = args.mib * 1024**2

    def fetch(offset):
        started = perf_counter()
        weights.read(offset, size)
        return perf_counter() - started

    for workers in args.workers:
        offsets = range(lo, lo + size * 8, size)
        if offsets[-1] + size > hi:
            raise ValueError("Benchmark range exceeds embedding table")
        setup_before = weights.http_setup_s
        body_before = weights.http_body_s
        started = perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            timings = list(pool.map(fetch, offsets))
        elapsed = perf_counter() - started
        print(json.dumps(dict(workers=workers, request_mib=args.mib, requests=len(timings),
                              seconds=elapsed, per_request_s=timings,
                              http_setup_worker_s=weights.http_setup_s-setup_before,
                              http_body_worker_s=weights.http_body_s-body_before,
                              effective_mib_s=args.mib*len(timings)/elapsed)), flush=True)


if __name__ == "__main__":
    main()
