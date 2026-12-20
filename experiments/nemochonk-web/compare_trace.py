"""Offline comparison of scalar routing against an exact-union batch trace.

Only accepts full JSONL traces from this experiment. A matching text and matching
sets on one prompt are not a comparison of logits, quality or general behavior.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

def load(path):
    grouped=defaultdict(list)
    events=[json.loads(line) for line in Path(path).read_text().splitlines()]
    if not events or events[0].get("event")!="layout" or events[-1].get("event")!="summary":
        raise ValueError(f"incomplete trace: {path}")
    for e in events:
        if e["event"]=="route":
            group=grouped[e["layer"]]
            if e["pass_index"]!=len(group)+1:
                raise ValueError("nonconsecutive pass")
            group.append(e)
    if set(grouped)!=set(events[0]["routed_layers"]):
        raise ValueError("incomplete layer coverage")
    shapes={tuple(r.get("rows",1) for r in rr) for rr in grouped.values()}
    if len(shapes)!=1:
        raise ValueError("layers used different batch shapes")
    return events[0],grouped,events[-1],shapes.pop()

def compare(a,b,prompt_positions):
    m0,old,s0,rows0=load(a)
    m1,new,s1,rows1=load(b)
    if any(m0[k]!=m1[k] for k in ("source","size","fixed_bytes","routed_layers")):
        raise ValueError("not the same model layout")
    if any(r!=1 for r in rows0) or not rows1 or min(rows1)<1 or sum(rows1)!=len(rows0) or not 0<prompt_positions<=len(rows0):
        raise ValueError("expected scalar reference and identical position counts")
    spans=[]
    i=0
    for j,n in enumerate(rows1):
        equal=bytes0=bytes1=missing=added=0
        for layer,rr in old.items():
            expected=set().union(*(set(r["ids"]) for r in rr[i:i+n]))
            got=set(new[layer][j]["ids"])
            equal+=got==expected; missing+=len(expected-got);added+=len(got-expected)
            bytes0+=sum(r["http_bytes"] for r in rr[i:i+n]);bytes1+=new[layer][j]["http_bytes"]
        spans.append(dict(first_position=i+1,positions=n,exact_layer_unions=equal,
                          ids_missing=missing,ids_added=added,old_expert_http_bytes=bytes0,
                          new_expert_http_bytes=bytes1))
        i+=n
    if any(s["first_position"]<=prompt_positions<s["first_position"]+s["positions"]-1 for s in spans):
        raise ValueError("one batch crosses the supplied prefill/decode boundary")
    return dict(layers=len(old),prompt_positions=prompt_positions,output_text_equal=s0["text"]==s1["text"],
                old_http_body_bytes=s0["http_bytes"],new_http_body_bytes=s1["http_bytes"],
                old_successful_requests=s0["requests"],new_successful_requests=s1["requests"],batches=spans)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("scalar");p.add_argument("batched")
    p.add_argument("--prompt-positions",type=int,required=True)
    args=p.parse_args()
    print(json.dumps(compare(args.scalar,args.batched,args.prompt_positions),indent=2))
