"""Reconcile observed successful ranges with the expert routing for one cold run."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("trace", type=Path)
p.add_argument("output", type=Path)
a = p.parse_args()
events = [json.loads(line) for line in a.trace.read_text().splitlines() if line.strip()]
complete = [row for row in events if row["event"] == "complete"]
if len(complete) != 1:
    raise SystemExit(f"Expected one completed inference; found {len(complete)}")
end = complete[0]
http = [row for row in events if row["event"] == "http"]
route = [row for row in events if row["event"] == "route"]
shards = sorted(row["shard"] for row in events if row["event"] == "header")
by_layer = Counter(row["layer"] for row in route)
observed = Counter((row["shard"], row["start"], row["bytes"]) for row in http)
expected = Counter()
for row in route:
    for span in row["ranges"]:
        sid, offset = divmod(span["virtual_start"], 1 << 44)
        expected[(shards[sid], offset, span["bytes"])] += 1
expert_hits = Counter((row["shard"], row["start"], row["bytes"]) for row in events
                      if row["event"] == "expert_ram_hit")
exact = sum((observed & expected).values())
missing = list((expected - (observed + expert_hits)).items())
samples = [row for row in events if row["event"] == "token"]
if samples:
    assert [row["token_id"] for row in samples] == end["generated_token_ids"], samples
    assert sum(row["http_interval_bytes"] for row in samples) == end["http_bytes"], samples
    assert sum(row["http_interval_requests"] for row in samples) == end["requests"], samples
setup = [row["setup_s"] for row in http if "setup_s" in row]
body = [row["body_s"] for row in http if "body_s" in row]
payload = sum(row["bytes"] for row in http)
assert payload == end["http_bytes"] and len(http) == end["requests"], (payload, end)
result = {
    "generated_token_ids": end["generated_token_ids"],
    "elapsed_s": end["elapsed_s_total"],
    "peak_rss_bytes": end["peak_rss_bytes"],
    "checkpoint_bytes": end["checkpoint_bytes"],
    "successful_range_payload_bytes": payload,
    "checkpoint_payload_ratio": payload / end["checkpoint_bytes"],
    "successful_range_requests": len(http),
    "failed_http_attempts_reported": sum(row["event"] == "http_error" for row in events),
    "median_request_setup_s": median(setup) if setup else None,
    "median_request_body_s": median(body) if body else None,
    "router_passes": len(route),
    "distinct_layers": len(by_layer),
    "top_k_per_token": sorted({row["top_k"] for row in route}),
    "experts_selected_per_pass": [len(row["expert_ids"]) for row in route],
    "planned_expert_slice_reads": sum(expected.values()),
    "exact_http_matches_to_planned_expert_slices": exact,
    "expert_planned_payload_bytes": sum(row["selected_expert_bytes"] for row in route),
    "exact_ram_hits_to_planned_expert_slices": sum((expert_hits & expected).values()),
    "missing_exact_range_matches": missing,
    "tokens": samples,
}
a.output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result))
