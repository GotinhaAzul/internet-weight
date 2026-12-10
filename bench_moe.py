"""Run sequential cold-process BF16 profiles against the pinned official MoE."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys

COMMON = ("generate --moe --moe-http2 --raw-prompt "
          "--threads 4 --http-workers 8 --overlap-startup --prefetch-next-layer "
          "--prefetch-depth 3 --decoder-page-mib 192 --head-page-rows 16384 --progress").split()
PIPELINE = "--moe-fast-header --moe-rolling --moe-head-prefetch-mib 768".split()
LIGHT = ["--moe-fast-header", "--moe-rolling"]
PROFILES = {
    "baseline": [],
    "pipeline-8": PIPELINE,
    "pipeline-12": [*PIPELINE, "--http-workers", "12"],
    "pipeline-16": [*PIPELINE, "--http-workers", "16", "--moe-head-prefetch-mib", "1152"],
    "light-8": LIGHT,
    "decode-common": [*LIGHT, "--moe-common-cache-mib", "4608"],
    "decode-common-experts": [*LIGHT, "--moe-common-cache-mib", "4608", "--ram-cache-mib", "1024"],
    "decode-expert-priority": [*LIGHT, "--moe-common-cache-mib", "2816", "--ram-cache-mib", "2816",
                               "--moe-head-inflight", "2"],
    "decode-common-experts-full": [*LIGHT, "--moe-common-cache-mib", "4608", "--ram-cache-mib", "2816"],
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="must not exist; all output is benchmark data, not weights")
    p.add_argument("profiles", nargs="*", metavar="PROFILE", help=", ".join(PROFILES))
    p.add_argument("--prompt", default="Hello", help="raw prompt, without a chat template")
    p.add_argument("--tokens", type=int, default=1, help="requested generated tokens")
    args = p.parse_intermixed_args()
    if args.tokens <= 0:
        p.error("--tokens must be positive")
    bad = set(args.profiles) - PROFILES.keys()
    if bad:
        p.error("unknown profile(s): " + ", ".join(sorted(bad)))
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    logs = []
    reference = None
    defaults = ("baseline", "pipeline-8", "pipeline-12", "pipeline-16", "light-8")
    for i, profile in enumerate(args.profiles or defaults, 1):
        out = root / f"{i:02d}-{profile}"
        out.mkdir()
        engine = Path(__file__).with_name("engine.py").resolve()
        cmd = [sys.executable, "-u", str(engine), *COMMON,
               "--prompt", args.prompt, "--max-new-tokens", str(args.tokens), "--trace-jsonl", str(out/"trace.jsonl"), *PROFILES[profile]]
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
        ids = stats.get("token_ids") if stats else None
        valid = bool(ids and len(ids) == args.tokens and (args.prompt != "Hello" or ids[0] == 9259))
        if valid and reference is None:
            reference = ids
        result = dict(profile=profile, requested_tokens=args.tokens, started_at=now, returncode=rc,
                      metrics=stats, matches_reference=bool(valid and ids == reference))
        logs.append(result)
        (root/"measurements.json").write_text(json.dumps(logs, indent=2)+"\n")
        print(json.dumps(result), flush=True)
        if rc or not result["matches_reference"]:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
