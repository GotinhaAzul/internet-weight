"""Run sequential cold-process BF16 profiles against the pinned official MoE."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys

COMMON = ("generate --moe --moe-http2 --raw-prompt --prompt Hello --max-new-tokens 1 "
          "--threads 4 --http-workers 8 --overlap-startup --prefetch-next-layer "
          "--prefetch-depth 3 --decoder-page-mib 192 --head-page-rows 16384 --progress").split()
PIPELINE = "--moe-fast-header --moe-rolling --moe-head-prefetch-mib 768".split()
PROFILES = {
    "baseline": [],
    "pipeline-8": PIPELINE,
    "pipeline-12": [*PIPELINE, "--http-workers", "12"],
    "pipeline-16": [*PIPELINE, "--http-workers", "16", "--moe-head-prefetch-mib", "1152"],
    "light-8": [*PIPELINE, "--moe-head-prefetch-mib", "0"],
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="must not exist; all output is benchmark data, not weights")
    p.add_argument("profiles", nargs="*", metavar="PROFILE", help=", ".join(PROFILES))
    args = p.parse_args()
    bad = set(args.profiles) - PROFILES.keys()
    if bad:
        p.error("unknown profile(s): " + ", ".join(sorted(bad)))
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    logs = []
    for i, profile in enumerate(args.profiles or PROFILES, 1):
        out = root / f"{i:02d}-{profile}"
        out.mkdir()
        engine = Path(__file__).with_name("engine.py").resolve()
        cmd = [sys.executable, "-u", str(engine), *COMMON,
               "--trace-jsonl", str(out/"trace.jsonl"), *PROFILES[profile]]
        (out/"command.json").write_text(json.dumps(cmd, indent=2) + "\n")
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        with (out/"stdout.txt").open("wb") as stdout, (out/"stderr.log").open("wb") as stderr:
            rc = subprocess.run(cmd, stdout=stdout, stderr=stderr,
                                env={**os.environ, "IW_TELEMETRY": "1", "OMP_NUM_THREADS": "4"}).returncode
        stats = None
        for line in (out/"stderr.log").read_text().splitlines():
            if not line.startswith("{"):
                continue
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if "token_ids" in item:
                stats = item
        result = dict(profile=profile, started_at=now, returncode=rc, metrics=stats,
                      matches_reference=bool(stats and stats.get("token_ids") == [9259]))
        logs.append(result)
        (root/"measurements.json").write_text(json.dumps(logs, indent=2)+"\n")
        print(json.dumps(result), flush=True)
        if rc or not result["matches_reference"]:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
