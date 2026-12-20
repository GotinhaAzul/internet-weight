"""Replay observed route sets, without fetching or treating simulated timing as measured."""
import argparse
from collections import OrderedDict
import json
from pathlib import Path

from weights import M
from retention import LayerRetention


def by_case(path):
    events = [json.loads(line) for line in Path(path).read_text().splitlines()]
    layout = next(e for e in events if e["event"]=="layout")
    cases = {}
    for e in events:
        case = e.get("case", "single")
        if e["event"]=="route":
            cases.setdefault(case, []).append(e)
    return layout, cases


def layer_bytes(layout, routes):
    d = {int(k): n for k, n in layout.get("expert_bytes_by_layer", {}).items()}
    for e in routes:
        if e["http_bytes"] and e["miss"] and e["http_bytes"] % e["miss"] == 0:
            n = e["http_bytes"]//e["miss"]
            if e["layer"] in d and d[e["layer"]]!=n:
                raise ValueError("trace has inconsistent layer span sizes or admitted extra bytes")
            d[e["layer"]] = n
    if set(d)!=set(layout["routed_layers"]):
        raise ValueError("not enough data to infer all layer sizes")
    return d


def replay(routes, sizes, limit, policy, prompt_positions):
    cache, known = OrderedDict(), set()
    used = 0
    per = {}
    retain = LayerRetention(sizes) if policy=="layer-retain" else None
    for e in routes:
        layer = e["layer"]
        need = {(layer, i) for i in e["ids"]}
        unit = sizes[layer]
        n = len(need-cache.keys())*unit
        p = per.setdefault(e["pass_index"], [e.get("rows",1),0,0,set()])
        if p[0]!=e.get("rows",1) or layer in p[3]:
            raise ValueError("bad layer/shape in pass")
        p[1] += n
        p[2] += len(need-known)*unit
        p[3].add(layer)
        known.update(need)
        if len(need)*unit>limit:
            raise ValueError("cache is too small for this graph")
        for key in sorted(need.intersection(cache)):
            cache.move_to_end(key)
        if retain is not None:
            for key in reversed(retain.victims(cache, need, used+n-limit)):
                cache.move_to_end(key, last=False)
        while used+n>limit:
            key, _ = cache.popitem(last=False)
            if key in need:
                raise RuntimeError("policy would evict a needed expert")
            used -= sizes[key[0]]
        for key in sorted(need-cache.keys()):
            cache[key] = True
        used += n
    count = 0
    out = []
    for i, (rows, byte_count, first_ever, layers) in sorted(per.items()):
        if layers!=set(sizes) or count<prompt_positions<count+rows:
            raise ValueError("incomplete trace or wrong prompt boundary")
        out.append(dict(pass_index=i, stage="prompt" if count<prompt_positions else "decode",
                        rows=rows, pager_bytes=byte_count, first_ever_expert_bytes=first_ever))
        count += rows
    if count<prompt_positions:
        raise ValueError("missing prompt positions")
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace")
    ap.add_argument("--case")
    ap.add_argument("--cache-mib", type=int, default=256)
    ap.add_argument("--prompt-positions", type=int, required=True)
    a=ap.parse_args()
    layout, traces=by_case(a.trace)
    rs=traces[a.case] if a.case else next(iter(traces.values()))
    sizes=layer_bytes(layout,rs)
    print(json.dumps({p:replay(rs,sizes,a.cache_mib*M,p,a.prompt_positions) for p in ("lru","layer-retain")},indent=2))
