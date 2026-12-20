"""Audit a completed cold LRU/retention pair and estimate its bandwidth limits.

Controller wait includes fetching, paging, and controller overhead. It is not
an independent measurement of CPU compute or of a faster transport.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from replay_retention import layer_bytes, replay
from weights import M

POLICIES=("lru","layer-retain")

def report(trace, gbps=1.0, target=5.0):
    if gbps<=0 or target<=0:
        raise ValueError("positive link and target required")
    rows=[json.loads(line) for line in Path(trace).read_text().splitlines()]
    if len(rows)<4 or rows[0]["event"]!="layout" or rows[-1]["event"]!="comparison":
        raise ValueError("trace must contain a finished paired run")
    layout, result=rows[0],rows[-1]
    ready, = (e for e in rows if e["event"]=="fixed_ready")
    if not result["routes_equal"] or not result["output_stdout_equal"]:
        raise ValueError("not a parity-checked pair")
    arms={}
    keys={}
    prior_bytes, prior_get=ready["http_bytes"],ready["requests"]
    for p in POLICIES:
        here=[e for e in rows if e.get("case")==p]
        if here[0]["event"]!="case_start" or here[-1]["event"]!="expert_cache_cleared":
            raise ValueError("arm missing start or cold-cache reset")
        if ready["fixed_memfd_allocated_bytes"]!=here[-1]["fixed_memfd_allocated_bytes"]:
            raise ValueError("routed pages were not reset to the fixed allocation")
        s, = (e for e in here if e["event"]=="summary")
        if not s["no_persistent_weight_file"] or not s["zero_swap"]:
            raise ValueError("arm violates RAM-only runtime")
        route=[e for e in here if e["event"]=="route"]
        keys[p]=[(e["layer"],e["rows"],e["ids"]) for e in route]
        n=s["native_decode_steps"]
        if n<8 or s["native_decode_s"]<=0:
            raise ValueError("insufficient native post-first-token steps")
        repl=replay(route,layer_bytes(layout,route),s["cache_mib"]*M,p,s["native_prompt_positions"])
        actual={}
        for e in route:
            r=actual.setdefault(e["pass_index"],Counter())
            r["bytes"]+=e["http_bytes"];r["gets"]+=e["requests"]
            r["miss_layers"]+=e["miss"]>0
            r["blocked_s"]+=e["elapsed_s"]
        if any(a["pager_bytes"]!=actual[a["pass_index"]]["bytes"] for a in repl):
            raise ValueError("causal replay does not agree with observed HTTP body bytes")
        phases=[]
        for x in repl:
            if x["stage"]=="decode":
                a=actual[x["pass_index"]]
                phases.append(dict(body_bytes=a["bytes"],successful_requests=a["gets"],layers_with_misses=a["miss_layers"],
                                   controller_wait_seconds=a["blocked_s"],first_ever_expert_bytes=x["first_ever_expert_bytes"]))
        b=sum(x["body_bytes"] for x in phases); r=sum(x["successful_requests"] for x in phases)
        first=[x["first_ever_expert_bytes"] for x in phases]
        if (len(phases),b,r,first)!=(n,s["decode_http_bytes"],s["decode_requests"],s["decode_first_ever_bytes_by_position"]):
            raise ValueError("post-first-token accounting disagrees with measured summary")
        nbytes=sum(e["http_bytes"] for e in route)
        ngets=sum(e["requests"] for e in route)
        prior_bytes+=nbytes;prior_get+=ngets
        if (nbytes,ngets,prior_bytes,prior_get)!=(s["case_http_bytes"],s["case_requests"],s["http_bytes"],s["requests"]):
            raise ValueError("total traffic accounting failed")
        wait=sum(x["controller_wait_seconds"] for x in phases)
        if abs(s["decode_controller_wait_s"]-wait)>1e-6:
            raise ValueError("reported wait time differs from summed route waits")
        arms[p]=dict(cache_mib=s["cache_mib"],stdout=s["text"],
                     first_visible_after_backend_launch_s=s["first_visible_from_backend_s"],
                     measured_fixed_staging_s=ready["elapsed_s"],staging_plus_case_ttft_s=s["staging_plus_case_ttft_s"],
                     native_prompt_positions=s["native_prompt_positions"],native_prompt_eval_s=s["native_prompt_eval_s"],
                     native_decode_steps=n,native_decode_s=s["native_decode_s"],decode_tok_s=n/s["native_decode_s"],
                     body_bytes_per_decode_token=b/n,successful_requests_per_decode_token=r/n,
                     controller_seconds_per_token=wait/n,
                     outside_controller_seconds_per_token=(s["native_decode_s"]-wait)/n,
                     peak_accounted_bytes=s["peak_accounted_ram_bytes"],peak_memfd_bytes=s["peak_memfd_bytes"],
                     cold_expert_cache_hits=s["cache_hits"],cold_expert_cache_misses=s["cache_misses"],case_http_bytes=nbytes,
                     case_successful_requests=ngets,decode_positions=phases)
    if keys["lru"]!=keys["layer-retain"] or arms["lru"]["stdout"]!=arms["layer-retain"]["stdout"]:
        raise ValueError("non-identical routes or output")
    if (prior_bytes,prior_get)!=(result["http_bytes"],result["requests"]):
        raise ValueError("total comparison traffic accounting failed")
    a=arms["layer-retain"]
    first=[x["first_ever_expert_bytes"] for x in a["decode_positions"]]
    min_finite_bytes=max(0,layout["uncached_decode_expert_bytes"]-a["cache_mib"]*M)
    link=gbps*1e9/8
    first_avg=sum(first)/len(first)
    return dict(model=layout["source"],accepted_http_body_bytes=prior_bytes,successful_http_requests=prior_get,
                measured_fixed_stage_bytes=ready["http_bytes"],measured_fixed_stage_s=ready["elapsed_s"],
                same_output_text_and_routes=True,arms=arms,
                bandwidth_only=dict(assumed_link_gbps=gbps,target_tok_s=target,
                    maximum_bytes_per_token_at_target=link/target,
                    optimistic_minimum_bytes_per_decode_with_finite_cache=min_finite_bytes,
                    min_gbps_at_target_from_finite_capacity_only=target*min_finite_bytes*8e-9,
                    ideal_unlimited_demand_cache_first_ever_bytes_mean=first_avg,
                    maximum_tok_s_from_ideal_demand_retention_only=link/first_avg if first_avg else None,
                    min_gbps_at_target_from_ideal_demand_retention_only=target*first_avg*8e-9,
                    min_gbps_at_target_from_measured_retention_bytes=target*a["body_bytes_per_decode_token"]*8e-9,
                    notes="Conditional on these routes; no predictive prefetch. Ignores RTT, compute, and protocol overhead."))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace")
    p.add_argument("--gbps",type=float,default=1.0)
    p.add_argument("--target",type=float,default=5.0)
    a=p.parse_args()
    print(json.dumps(report(a.trace,a.gbps,a.target),indent=2))
