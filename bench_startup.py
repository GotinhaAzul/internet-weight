"""Compare bounded startup plans on the pinned origin."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.request import urlopen

from engine import BASE_URL, Weights

FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
KEYS = ("embed_tokens.weight", "embed_tokens_per_layer.weight")
PROMPT = "Quanto é dois mais dois?"
WORKERS = 8


def prepare(root, overlap):
    def download(name):
        with urlopen(f"{BASE_URL}/{name}", timeout=90) as response:
            Path(root, name).write_bytes(response.read(64 * 1024**2 + 1))

    started = perf_counter()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        if overlap:
            header = pool.submit(Weights)
            list(pool.map(download, FILES))
            weights = header.result()
        else:
            weights = Weights()
            list(pool.map(download, FILES))
    print(json.dumps({"phase": "startup", "overlap": overlap, "wall_s": perf_counter() - started}), flush=True)
    return weights


def plan(weights, ids, merge):
    planned = []
    for key in KEYS:
        ranges = []
        for token in ids:
            lo, hi, *_ = weights.span(key, token, 1)
            if merge and ranges and lo - ranges[-1][1] <= 32 * 1024 and hi - ranges[-1][0] <= 128 * 1024:
                start, _, members = ranges.pop()
                ranges.append((start, hi, members + [(lo, hi)]))
            else:
                ranges.append((lo, hi, [(lo, hi)]))
        planned.append(ranges)
    return planned


def measure(weights, groups, label):
    base_requests, base_bytes = weights.requests, weights.bytes_read
    setup, body = weights.http_setup_s, weights.http_body_s

    def read(span):
        start, end, members = span
        data = weights.read(start, end - start)
        return [hashlib.sha256(data[lo-start:hi-start]).hexdigest() for lo, hi in members]

    started = perf_counter()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        result = [h for group in groups for group_result in pool.map(read, group) for h in group_result]
    print(json.dumps({"phase": "embeddings", "variant": label, "wall_s": perf_counter() - started,
                      "requests": weights.requests-base_requests, "bytes": weights.bytes_read-base_bytes,
                      "setup_worker_s": weights.http_setup_s-setup, "body_worker_s": weights.http_body_s-body}), flush=True)
    return result


def main():
    from transformers import AutoTokenizer

    with TemporaryDirectory() as root:
        for overlap in (False, True, True, False):
            weights = prepare(root, overlap)
        tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
    ids = tokenizer.apply_chat_template([{"role": "user", "content": PROMPT}],
                                        add_generation_prompt=True, tokenize=True, return_dict=False)
    ids = sorted(set(ids))
    print(json.dumps({"unique_ids": len(ids)}), flush=True)
    original = plan(weights, ids, False)
    merged = plan(weights, ids, True)
    variants = {
        "separate": original,
        "shared": [sum(original, [])],
        "shared_merged": [sum(merged, [])],
    }
    expected = None
    for name in ("separate", "shared", "shared_merged", "shared_merged", "shared", "separate"):
        result = measure(weights, variants[name], name)
        if expected is None:
            expected = result
        assert result == expected, name


if __name__ == "__main__":
    main()
