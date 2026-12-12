"""Measure a bounded n-gram PLE prefetch policy before adding it to decode."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import statistics

from audit_q2_placement import FETCH
from ple_prompt_plan import load_plan, tokens_from_native
from ple_rows import MAX_ROWS

# Fixed public fixtures. Train on three domains and test the held-out fourth.
# These are tokenizer-produced text continuations, not outputs from Qwen.
FIXTURES = {
    "support": [
        "To reset the device, hold the power button for ten seconds. If the device does not restart, disconnect the charger and try again. You can verify the update by opening the settings page and checking the firmware version.",
        "Start by opening the settings page. Select the network tab and turn wireless connectivity off, then back on. If the connection is still unstable, restart the router and check whether another device can reach the same network.",
        "If the printer stops responding, remove the paper tray and check for loose sheets. Reinsert the tray and press the power button. If the status light keeps blinking, wait for the device to complete its startup checks.",
    ],
    "code": [
        "def unique(values):\n    seen = set()\n    for value in values:\n        if value not in seen:\n            seen.add(value)\n            yield value\n",
        "def load_config(path):\n    with open(path, encoding='utf-8') as handle:\n        data = json.load(handle)\n    if not isinstance(data, dict):\n        raise ValueError('expected a dictionary')\n    return data\n",
        "def batched(items, size):\n    if size <= 0:\n        raise ValueError('size must be positive')\n    for index in range(0, len(items), size):\n        yield items[index:index + size]\n",
    ],
    "story": [
        "The rain had finally stopped. Mira filled a thermos, tied her boots, and stepped into the alley. At the end of the street, someone had left a chair facing the river. A paper boat rested on its seat.",
        "When the train slowed, Theo looked up from his book. The platform was empty except for a woman holding a yellow umbrella. She waved once, then turned and walked toward the stairs without waiting for him to answer.",
        "A light blinked in the old tower. Every night it had blinked twice, but tonight there were three flashes. Nora set down the kettle and reached for the notebook she had promised not to open again.",
    ],
    "math": [
        "Let x be the number of tickets. The total cost is 3x + 5. Set this equal to 20, then subtract 5 from both sides. Divide by 3 to obtain x = 5. Check the result by substituting into the original equation.",
        "The sum of two consecutive integers is 39. Write them as n and n + 1. The equation becomes 2n + 1 = 39. Solving gives n = 19, so the two integers are 19 and 20.",
        "A box contains five red balls and three blue balls. The chance of drawing a red ball is five eighths. Without replacement, the second draw depends on the color drawn first, so multiply the conditional probabilities.",
    ],
}


def fit(sequences):
    counts = collections.defaultdict(collections.Counter)
    for seq in sequences:
        for i, token in enumerate(seq):
            for n in range(min(3, i) + 1):
                counts[tuple(seq[i-n:i])][token] += 1
    return counts


def rank(counts, history, cap):
    result = []
    for n in range(min(3, len(history)), -1, -1):
        bucket = counts.get(tuple(history[len(history)-n:]))
        if bucket is None:
            continue
        for token, _ in bucket.most_common(cap):
            if token not in result:
                result.append(token)
                if len(result) == cap:
                    return result
    return result


def rows_for(plan, candidate, history):
    return next(plan.rows((candidate,), previous=history))


def score(plan, seqs, counts, cap):
    samples = []
    for seq in seqs:
        # Provide eight known prompt positions before measuring each next position.
        for i in range(8, len(seq)):
            history = seq[max(0, i-3):i]
            demand = rows_for(plan, seq[i], history)
            candidates = rank(counts, history, cap)
            if not candidates or len(candidates) > cap:
                raise AssertionError("speculative width is unbounded")
            predicted = set.union(*(set(rows_for(plan, t, history)) for t in candidates))
            missing = set(demand) - predicted
            if len(predicted) > min(MAX_ROWS, 16*cap) or predicted & missing:
                raise AssertionError("row batch exceeds cap or duplicates fallback")
            # Exact fallback: the real row order is authoritative. Test with
            # deterministic synthetic 90-byte rows, not actual checkpoint data.
            def payload(rows):
                return {r: hashlib.shake_128(str(r).encode()).digest(90) for r in rows}
            cache = payload(predicted)
            cache.update(payload(missing))
            actual = b"".join(cache[r] for r in demand)
            expected = payload(demand)
            if actual != b"".join(expected[r] for r in demand):
                raise AssertionError("speculation changed demanded rows")
            samples.append((not missing, seq[i] in candidates, len(predicted), len(missing)))
    return samples


def aggregate(samples):
    ratio = statistics.mean(x[0] for x in samples)
    return {
        "decode_positions":len(samples),
        "no_demand_http_fraction":ratio,
        "candidate_token_hit_fraction":statistics.mean(x[1] for x in samples),
        "mean_speculative_response_bytes_per_token":90*statistics.mean(x[2] for x in samples),
        "max_speculative_response_bytes_per_token":90*max(x[2] for x in samples),
        "mean_fallback_response_bytes_per_token":90*statistics.mean(x[3] for x in samples),
        # Perfectly overlapped speculation gives this upper bound on mean RTT removed.
        "optimistic_mean_decode_wait_ms_at_50ms_RTT":50*(1-ratio),
        "optimistic_p95_decode_wait_ms_at_50ms_RTT":50 if ratio<0.95 else 0,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--core", type=Path, required=True)
    p.add_argument("--tokenize", type=Path, required=True)
    a = p.parse_args()
    core = a.core.resolve(strict=True)
    with core.open("rb") as f:
        plan = load_plan(f.read(2*FETCH))
    tokenizer = a.tokenize.resolve(strict=True)
    sequences = {domain:[tokens_from_native(tokenizer, core, text) for text in texts]
                 for domain, texts in FIXTURES.items()}
    results = {}
    for cap in (1, 4, 8, 16):
        pooled, by_domain = [], {}
        for domain, held_out in sequences.items():
            train = [seq for key, group in sequences.items() if key != domain for seq in group]
            samples = score(plan, held_out, fit(train), cap)
            by_domain[domain] = aggregate(samples)
            pooled.extend(samples)
        results[cap] = {"pooled":aggregate(pooled), "held_out_domains":by_domain}
    print(json.dumps({
        "scope":"Pinned Q2_0 PLE geometry and b13046 tokenizer on authored English and Python text; "
                "leave one domain out; no Qwen generation, actual network, or independent draft model.",
        "baseline_demand_bytes_per_token":1440,
        "short_or_late_speculation":"Not tested; perfect completion before demand was assumed.",
        "exact_fallback_test":"Synthetic 90-byte rows; final gather requests only authoritative IDs in original order.",
        "results_by_candidate_cap":results,
    }, indent=2))


if __name__ == "__main__":
    main()
