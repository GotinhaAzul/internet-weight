#!/usr/bin/env python3
"""Summarize exact Gemma routing and physical I/O from --trace-jsonl."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys


def summarize(events):
    routes = Counter()
    owners = defaultdict(set)
    reads = Counter()
    traffic = Counter()
    web_downloads = Counter()
    waits = Counter()
    first = peaks = done = None
    for e in events:
        event = e['event']
        if event == 'route':
            routes.update((e['layer'], expert) for expert in e['experts'])
        elif event == 'ranges':
            for expert, ranges in e['experts']:
                for offset, length in ranges:
                    owners[(offset, length)].add((e['layer'], expert))
        elif event == 'read':
            tier, source = e['tier'], e['source']
            reads[tier, source] += 1
            traffic[tier, source] += e['length']
            if (tier, source) == ('web', 'https'):
                web_downloads[e['offset'], e['length']] += 1
        elif event == 'wait':
            waits[e['layer']] += e['elapsed_ns']
        elif event == 'first_text':
            first = e['seconds']
        elif event == 'start':
            peaks = {k: e[k] for k in ('local_ram_bytes', 'web_ram_bytes')}
        elif event == 'done':
            done = e
    if done is None:
        raise ValueError('trace is incomplete (no done event)')
    web_bytes = traffic['web', 'https']
    if web_bytes != done['origin_bytes'] or sum(web_downloads.values()) != done['origin_reads']:
        raise ValueError('web trace and pager counters disagree')
    by_expert = Counter()
    for key, count in web_downloads.items():
        if len(owners[key]) == 1:
            by_expert[next(iter(owners[key]))] += key[1] * count
    first_download_bytes = sum(length for _, length in web_downloads)
    return {
        'first_text_s': first,
        'ram_cache_budget': peaks,
        'unique_routed_experts': len(routes),
        'reused_experts': sum(1 for count in routes.values() if count > 1),
        'route_selections': sum(routes.values()),
        'extra_route_selections': sum(routes.values()) - len(routes),
        'cache_reads': {f'{a}/{b}': v for (a, b), v in sorted(reads.items())},
        'bytes_by_tier_and_source': {f'{a}/{b}': v for (a, b), v in sorted(traffic.items())},
        'web_unique_ranges': len(web_downloads),
        'web_ranges_downloaded_again': sum(1 for count in web_downloads.values() if count > 1),
        'web_bytes_first_fetch_of_each_range': first_download_bytes,
        'web_bytes_repeat_fetches': web_bytes - first_download_bytes,
        'web_bytes_without_unique_expert_attribution': web_bytes - sum(by_expert.values()),
        'most_reused': [
            {'layer': layer, 'expert': expert, 'selections': count, 'web_bytes': by_expert[layer, expert]}
            for (layer, expert), count in routes.most_common(20)
        ],
        'most_web_bytes': [
            {'layer': layer, 'expert': expert, 'web_bytes': n, 'selections': routes[layer, expert]}
            for (layer, expert), n in by_expert.most_common(20)
        ],
        'layer_wait_s': {i: round(ns / 1e9, 4) for i, ns in sorted(waits.items())},
    }


if __name__ == '__main__':
    with Path(sys.argv[1]).open(encoding='utf-8') as f:
        print(json.dumps(summarize(json.loads(line) for line in f if line.strip()), indent=2))
