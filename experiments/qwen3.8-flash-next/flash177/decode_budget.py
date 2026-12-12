"""Recompute IQ3_S chat budget from pinned tensor geometry and real router logs.

The log carries one UNION per layer and graph microbatch. A batched prefill
union is not a per-position decode trace. Duplicate callback events are
accepted only until the next layer advances.
"""
import argparse
from collections import OrderedDict
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent


def groups(path, layers, topk, experts):
    last = None
    group = []
    for line in path.read_text().splitlines():
        if not line.startswith('IW_ROUTE '):
            continue
        _, layer, count, mask = line.split()
        layer, count = int(layer), int(count)
        mask = bytes.fromhex(mask)
        if len(mask)*8 != experts or count<1:
            raise ValueError('Bad router log record')
        key = layer, count, mask
        if last == key:
            continue
        if layer != len(group):
            raise ValueError(f'Out-of-order router event: got {layer}, expected {len(group)}.')
        ids = tuple(i for i in range(experts) if mask[i//8] & (1 << (i%8)))
        if not topk <= len(ids) <= topk*count:
            raise ValueError('Wrong union cardinality')
        group.append((layer,count,ids))
        last = key
        if len(group)==layers:
            yield group
            group=[]
    if group:
        raise ValueError('Truncated router pass; use --allow-tail only for a deliberately partial capture.')


def replay(path, sizes, topk, experts, cache, allow_tail=False):
    used = 0
    store = OrderedDict()
    passes = []
    source = groups(path,len(sizes),topk,experts)
    try:
        for sequence in source:
            misses = hits = payload = active = 0
            for layer,count,ids in sequence:
                need={(layer,i) for i in ids}
                size=sizes[layer]
                active+=len(need)*size
                if len(need)*size > cache:
                    raise ValueError('This cache could not serve one routed microbatch.')
                missing = sorted(need.difference(store))
                for item in sorted(need.intersection(store)):
                    store.move_to_end(item)
                needed = len(missing)*size
                while used+needed>cache:
                    evicted, n = store.popitem(last=False)
                    if evicted in need:
                        raise RuntimeError('LRU would evict a requested expert.')
                    used-=n
                for item in missing:
                    store[item]=size
                used+=needed
                payload+=needed
                misses+=len(missing)
                hits+=len(need)-len(missing)
            rows=[row for _,row,_ in sequence]
            passes.append({'pass':len(passes)+1,'kind':'batched_prefill' if max(rows)>1 else 'one_position',
                           'max_positions_in_layer':max(rows),'hits':hits,'misses':misses,'active_expert_union_bytes':active,
                           'exact_expert_miss_bytes':payload})
    except ValueError as e:
        if not allow_tail or not str(e).startswith('Truncated router pass;'):
            raise
    return passes


def bounds(sizes, topk, fixed, cache, rate, throughput, rtt):
    layers=len(sizes)
    active=topk*sum(sizes)
    remaining=max(0,active-cache)
    budget=rate*1e9/8/throughput
    ideal_ple_n=16
    return {
        'active_expert_bytes_per_decode_position':active,
        'min_exact_pager_expert_bytes_per_position':remaining,
        'link_budget_bytes_per_token':budget,
        'required_active_byte_hit_fraction_ignoring_other_costs':max(0,1-budget/active),
        'ideal_pager_ceiling_tokens_per_s':rate*1e9/8/remaining if remaining else None,
        'minimum_gbps_for_pager_at_target':(remaining*throughput*8)/1e9,
        'cold_fixed_download_floor_s':fixed/(rate*1e9/8),
        'batch_positions_minimum_if_perfect_expert_overlap':max(1,math.ceil(remaining/budget)),
        'per_layer_rpc_ideal_fp32_bytes_per_position':layers*2*2560*4,
        'per_layer_rpc_rtt_only_floor_ms_per_position':rtt*layers,
        'per_layer_rpc_rtt_only_ceiling_tokens_per_s':1000/(rtt*layers) if rtt else None,
        'ple_response_bytes_per_position_before_hits':ideal_ple_n*90,
        'ple_id_bytes_per_position_before_hits':ideal_ple_n*4,
        'dense_ple_one_rpc_rtt_only_floor_ms':rtt,
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--log',type=Path,default=BASE/'evidence/backend.log')
    p.add_argument('--layout',type=Path,default=BASE/'evidence/iq3-s-layout-bytes.json')
    p.add_argument('--cache-mb',type=int,default=180)
    p.add_argument('--gbps',type=float,default=1.)
    p.add_argument('--tps',type=float,default=5.)
    p.add_argument('--rtt-ms',type=float,default=20.)
    p.add_argument('--allow-tail',action='store_true')
    a=p.parse_args()
    if not (math.isfinite(a.gbps) and math.isfinite(a.tps) and math.isfinite(a.rtt_ms)
            and a.gbps>0 and a.tps>0 and a.cache_mb>0 and a.rtt_ms>=0):
        p.error('Bandwidth, target throughput and cache must be positive; RTT must be nonnegative.')
    d=json.loads(a.layout.read_text())
    sizes=d['expert_bytes_per_layer']
    if len(sizes)!=48 or any(type(v) is not int or v<=0 for v in sizes) or d['top_k']!=10 or d['experts']!=512:
        raise ValueError('Not a Flash-Next IQ3_S layout')
    events=[json.loads(line) for line in (BASE/'evidence/events.jsonl').read_text().splitlines() if line]
    old=next(x for x in events if x['event']=='layout')
    if old['revision']!=d['revision']:
        raise ValueError('Layout and recorded run use different revisions')
    cache=a.cache_mb*10**6
    print(json.dumps({'checkpoint_revision':d['revision'],'cache_bytes':cache,'link_gbps':a.gbps,'target_tps':a.tps,'rtt_ms':a.rtt_ms,
         'bounds':bounds(sizes,d['top_k'],old['fixed_bytes'],cache,a.gbps,a.tps,a.rtt_ms),
         'recorded_trace':replay(a.log,sizes,d['top_k'],d['experts'],cache,a.allow_tail),
         'note':'Decimal MB/GB. Expert payload excludes range coalescing overhead, protocol, PLE, compute, and latency.'},indent=2))


if __name__=='__main__':
    main()
