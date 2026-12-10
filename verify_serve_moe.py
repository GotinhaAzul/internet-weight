"""Independently reconcile HTTP ranges, expert cache hits and HTTP responses."""
import argparse
from collections import Counter
import json
from pathlib import Path

from moe_weights import BLOCK


def verify(root):
    report=json.loads((root/"measurements.json").read_text())
    if not report["verified"]:
        raise ValueError("benchmark did not complete within its RSS/swap budget")
    raw=[json.loads(s) for s in (root/"trace.jsonl").read_text().splitlines()]
    names=sorted(r["shard"] for r in raw if r["event"]=="header")
    groups=[]
    active=None
    for e in raw:
        kind=e["event"]
        if kind=="request_start":
            assert active is None
            active=[e]
        elif active is not None:
            active.append(e)
            if kind=="request_complete":
                groups.append(active)
                active=None
    assert active is None and len(groups)==len(report["requests"])>=2
    checked=[]
    for group,request in zip(groups,report["requests"]):
        rid=request["request_id"]
        start,done=group[0],group[-1]
        assert start["request_id"]==done["request_id"]==rid
        assert start["input_tokens"]==request["input_tokens"]
        key=lambda x: (x["shard"],x["start"],x["bytes"])
        responses=Counter(key(x) for x in group if x["event"]=="http")
        hits=Counter(key(x) for x in group if x["event"]=="expert_ram_hit")
        expected=Counter()
        for route in (r for r in group if r["event"]=="route"):
            for span in route["ranges"]:
                sid,offset=divmod(span["virtual_start"],BLOCK)
                expected[names[sid],offset,span["bytes"]]+=1
        assert expected and not expected-(responses+hits), "expert ranges not accounted for"
        count=sum(responses.values())
        payload=sum(k[2]*n for k,n in responses.items())
        assert payload==request["http_bytes"]==done["http_bytes"]
        assert count==request["range_requests"]==done["range_requests"]
        assert hits.total()==request["cache_hit_count"]["experts"]
        assert sum(k[2]*n for k,n in hits.items())==request["cache_hit_bytes"]["experts"]
        streamed=[json.loads(s) for s in (root/f"response-{rid}.jsonl").read_text().splitlines()]
        assert streamed[-1]["event"]=="done"
        ids=[e["token_id"] for e in streamed[:-1]]
        assert ids==streamed[-1]["token_ids"]==request["token_ids"]==done["token_ids"]
        assert ids==[e["token_id"] for e in group if e["event"]=="server_token"]
        checked.append({"request_id":rid,"routed_expert_ranges":expected.total(),
                        "expert_ram_hits":hits.total(),"http_ranges":count,"http_bytes":payload,
                        "failed_http_attempts":sum(r["event"]=="http_error" for r in group),
                        "token_ids":ids})
    assert report["observed_peak_rss_bytes"]<=report["process_rss_limit_bytes"]
    assert report["observed_peak_swap_bytes"]==0 and not report["checkpoint_files_in_run"]
    return {"verified":True,"requests":checked}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("result",type=Path)
    args=p.parse_args()
    print(json.dumps(verify(args.result),indent=2))
