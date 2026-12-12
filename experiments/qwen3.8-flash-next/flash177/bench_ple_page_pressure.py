"""Compare page-cache tails with real Linux memfd/mmap but no backend or network."""
import argparse
from dataclasses import dataclass
import importlib.util
import json
import math
import mmap
import os
from pathlib import Path
import random
import statistics
import time

from run_flash import memfd
from run_ple_only import PLEPageWindow


@dataclass
class Layout:
    stride: int = 90
    start: int = 192


def value(row):
    return row.to_bytes(4, 'little') + bytes([1 + row % 251]) * 86


class Rows:
    def fetch(self, ids):
        return b''.join(map(value, ids))


def replay(cls, cap, seed):
    page = os.sysconf('SC_PAGE_SIZE')
    cap_bytes = cap * 1024**2
    cap_pages = cap_bytes // page
    layout = Layout()
    # Prime to leave 7 free pages; then send new 16-row requests. Spread pages out
    # like sparse lookups (no adjacent page IDs), and revisit a small hot set.
    rng = random.Random(seed)
    primed = cap_pages - 8
    pressure_batches = 300
    total = primed + 12 * pressure_batches
    universe = rng.sample(range(1, total * 3), total)
    ids = [(p * 2 * page - layout.start + 89) // 90 for p in universe]
    hot = ids[::max(1, primed // 4)][:4]
    priming = [ids[i:min(i + 16, primed)] for i in range(0, primed, 16)]
    press = [hot + ids[i:i+12] for i in range(primed, total, 12)]
    size = layout.start + (max(ids) + 1) * layout.stride
    fd = memfd('bench-ple-pressure', size)
    rows = Rows()
    counts, ns, victim_counts, peak = [], [], [], 0
    try:
        os.pwrite(fd, b'H' * layout.start, 0)
        cache = cls(fd, layout, cap_bytes)
        with mmap.mmap(fd, size, access=mmap.ACCESS_READ) as source:
            for step, batch in enumerate(priming + press):
                before = cache.evicted
                t0 = time.perf_counter_ns()
                count = cache.install(batch, rows)
                ns_elapsed = time.perf_counter_ns() - t0
                actual = os.fstat(fd).st_blocks * 512
                assert actual <= cap_bytes, (actual, cap_bytes)
                peak = max(peak, actual)
                for row in batch:
                    at = layout.start + layout.stride * row
                    assert source[at:at + layout.stride] == value(row), (step, row)
                if step >= len(priming):
                    ns.append(ns_elapsed)
                    counts.append(count)
                    victim_counts.append(cache.evicted - before)
            assert source[:layout.start] == b'H' * layout.start
    finally:
        os.close(fd)
    assert any(victim_counts)
    p = sorted(ns)
    return {'cap_mib': cap, 'seed': seed, 'pressure_batches': len(ns),
            'peak_ple_backing_bytes': peak, 'exact_rows_checked': sum(map(len, priming + press)),
            'pressure_rows_downloaded': sum(counts),
            'max_pages_evicted_one_batch': max(victim_counts),
            'first_pressure_batch_ms': round(ns[0] / 1e6, 6),
            'pressure_median_ms': round(statistics.median(p) / 1e6, 6),
            'pressure_p95_ms': round(p[math.ceil(.95 * len(p))-1] / 1e6, 6),
            'pressure_max_ms': round(max(p) / 1e6, 6)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-controller', type=Path, required=True,
                   help='run_ple_only.py extracted from bulk-eviction commit d83cc5f')
    p.add_argument('--caps-mib', type=int, nargs='+', default=[8,64,192])
    p.add_argument('--seeds', type=int, nargs='+', default=[42,43,44])
    a = p.parse_args()
    if any(not 1 <= n <= 192 for n in a.caps_mib):
        p.error('Caps must be between 1 and 192 MiB.')
    spec = importlib.util.spec_from_file_location('bulk_ple_controller', a.baseline_controller)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    trials = []
    for cap in a.caps_mib:
        for seed in a.seeds:
            choices = [('bulk', baseline.PLEPageWindow), ('incremental', PLEPageWindow)]
            if seed % 2:
                choices.reverse()
            for name, implementation in choices:
                trials.append({'policy': name, **replay(implementation, cap, seed)})
    print(json.dumps({'scope': 'Generated exact 90-byte rows, real Linux memfd/mmap. '
                       'Sampled controller installation only, not inference, HTTP or total RAM.',
                       'page_bytes': os.sysconf('SC_PAGE_SIZE'), 'trials': trials}, indent=2))


if __name__ == '__main__':
    main()
