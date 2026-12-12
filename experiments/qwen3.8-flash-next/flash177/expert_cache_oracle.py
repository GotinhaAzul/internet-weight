"""Exact, offline MILP retention ceiling on a finite observed expert trace."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from decode_budget import BASE, groups, replay


def oracle(events, cap_bytes, scored_start):
    """Optimize byte hits after scored_start, with demand-only loading.

    Each binary variable keeps one exact (layer,expert) tensor between two
    consecutive uses. Interior events also need to hold their full demand
    union while any selected, inactive intervals remain pinned.
    """
    prior={}
    intervals=[]
    sizes=[sum(event.values()) for event in events]
    if not sizes or max(sizes)>cap_bytes:
        raise ValueError('The cache cannot hold one demanded layer union.')
    for t,event in enumerate(events):
        for key,n in sorted(event.items()):
            if key in prior:
                a,w=prior[key]
                if w!=n:
                    raise ValueError('Expert size changed within run.')
                if t>=scored_start:
                    intervals.append((a,t,n,key))
            prior[key]=(t,n)
    if not intervals:
        return [0]*len(events),len(intervals),max(sizes)
    rr,cc,card=[],[],[]
    for i,(a,b,n,_) in enumerate(intervals):
        for t in range(a+1,b):
            rr.append(t); cc.append(i); card.append(n/1024)
    mat=csc_matrix((card,(rr,cc)),shape=(len(events),len(intervals)))
    result=milp(-np.array([n/1024 for _,_,n,_ in intervals]),
                integrality=np.ones(len(intervals)),
                bounds=Bounds(np.zeros(len(intervals)),np.ones(len(intervals))),
                constraints=LinearConstraint(mat,0,(cap_bytes-np.asarray(sizes))/1024),
                options={'mip_rel_gap':0.,'time_limit':60.})
    if not result.success:
        raise RuntimeError(f'No certified integer optimum: {result.message}')
    chosen=[intervals[i] for i,v in enumerate(result.x) if v>.5]
    if any(abs(v-round(v))>1e-6 for v in result.x):
        raise RuntimeError('Optimizer returned fractional retention.')
    hits=[0]*len(events)
    peaks=sizes[:]
    for a,b,n,key in chosen:
        assert events[a][key]==events[b][key]==n
        assert all(key not in events[t] for t in range(a+1,b))
        hits[b]+=n
        for t in range(a+1,b):
            peaks[t]+=n
    assert max(peaks)<=cap_bytes and all(h<=n for h,n in zip(hits,sizes,strict=True))
    return hits,len(intervals),max(peaks)


def check_tiny():
    # Two 2-byte values may be retained across a 1-byte request, but a 4-byte
    # cap forces one out. Future access to B makes B the valuable choice.
    a,b,c='a','b','c'
    events=[{a:2,b:2},{c:1},{b:2},{a:2}]
    for cap,optimal in [(4,2),(5,4)]:
        hits,_,peak=oracle(events,cap,1)
        assert sum(hits)==optimal and peak<=cap


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache-mb',nargs='+',type=int,default=[180,512,1024,1474,2048])
    a=p.parse_args()
    if any(not 1<=x<=4000 for x in a.cache_mb):
        p.error('Choose a positive MiB-scale capacity in decimal MB (1–4000).')
    check_tiny()
    path=BASE/'evidence'/'iq3-s-three-tokens-backend.log'
    layout=json.loads((BASE/'evidence'/'iq3-s-layout-bytes.json').read_text())
    sizes=layout['expert_bytes_per_layer']
    parts=list(groups(path,len(sizes),10,512))
    if len(parts)!=3 or not any(count>1 for _,count,_ in parts[0]) or any(
            count!=1 for group in parts[1:] for _,count,_ in group):
        raise ValueError('Expected one batched prompt and two actual one-position decodes.')
    events=[{(l,i):sizes[l] for i in ids} for g in parts for l,_,ids in g]
    touched=set().union(*(e.keys() for e in events[:48]))
    novelty=[]
    for i in (1,2):
        now=set().union(*(e.keys() for e in events[i*48:(i+1)*48]))
        novelty.append(sum(sizes[layer] for layer,expert in now-touched))
        touched.update(now)
    res=[]
    for mb in a.cache_mb:
        cap=mb*10**6
        lru=replay(path,sizes,10,512,cap)
        hits,n,peak=oracle(events,cap,48)
        opt=[sum(sum(e.values()) for e in events[i*48:(i+1)*48])-sum(hits[i*48:(i+1)*48])
             for i in (1,2)]
        for j,used in enumerate(opt):
            assert used>=novelty[j]
        lru_bytes=[row['exact_expert_miss_bytes'] for row in lru[1:]]
        assert sum(opt)<=sum(lru_bytes)
        res.append({'cache_bytes':cap,'optimal_total_two_decode_miss_bytes':sum(opt),
                    'lru_total_two_decode_miss_bytes':sum(lru_bytes),
                    'one_optimal_plan_miss_bytes_by_decode':opt,
                    'lru_miss_bytes_by_decode':lru_bytes,'candidate_reuse_intervals':n,
                    'peak_capacity_used_bytes':peak,
                    'two_decode_bandwidth_only_ceiling_tps_at_1gbps':250000000/sum(opt)})
    print(json.dumps({'scope':'Exact optimizer of demand-only retention on two actual IQ3_S decode positions '
                    'with full knowledge of future layer demands; not a production caching strategy.',
                     'trace_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                     'first_use_bytes_by_decode_even_with_infinite_demand_only_cache':novelty,
                     'total_active_bytes_per_decode':sum(sizes)*10,
                     'per_token_budget_at_1gbps_5tps_bytes':25000000,
                     'cache_cases':res,
                     'limits':['The trace is very short, not a representative prompt suite.',
                               'No predictive fetch, coalescing, PLE, network or computation latency.',
                               'Optimizer minimizes total misses across both positions; each output position is not minimized alone.',
                               'Upper end of cache sweep spends almost all space beyond fixed weights; excludes runtime overhead.']},
                    indent=2))


if __name__=='__main__':
    main()
