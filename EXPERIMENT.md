# Run Gemma 4 E4B IT with web-hosted weights

Inference runs locally on the CPU. The weight host serves static files.
The engine starts without a local checkpoint, fetches ranges from the pinned
official safetensors, and releases layer weights after use. It does not
write weights to disk or fall back to a local model. The tokenizer and
configuration pass through a temporary directory; the prompt, activations
and KV cache stay in the local process.

## Run on Linux

From the repository root, with Python 3.11 or later:

```sh
python -m venv .venv && . .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
mkdir -p .tmp .cache && export TMPDIR="$PWD/.tmp" XDG_CACHE_HOME="$PWD/.cache" HF_HOME="$PWD/.hf"
python engine.py generate --progress --prompt "What is two plus two?"
```

The default generation is deterministic and asks for one token.
`python engine.py probe` checks the source without starting PyTorch.
`--base-url URL` can point to another static host serving the same files.
The source must return HTTP 206 and the exact requested range; HTTP 200
is rejected. The default is the pinned official Hugging Face revision.

Even one token from this dense model can require several GB of traffic.
The engine fetches adjacent tensors in parallel; use `--http-workers 1`
for a serial comparison. Diagnostics include token IDs, end-to-end TTFT
and token rate, peak RSS, and the number and size of successful weight
ranges. CPU inference uses no VRAM.

## Optional local reference

```sh
python reference.py "/path/to/gemma-4-E4B-it" --prompt "What is two plus two?"
```

The separate Transformers reference needs enough RAM for a local copy of
the same revision. Compare token IDs, not just decoded text.
`python smoke_test.py` runs the actual CLI against a small Gemma fixture
on a local HTTP server. It verifies three tokens against Transformers,
reconciles range counts, and requires HTTP 404 and invalid HTTP 200
responses to fail without output.

## BF16 prefetch A/B

```sh
python engine.py generate --progress --prompt "Quanto é dois mais dois?"
python engine.py generate --progress --prompt "Quanto é dois mais dois?" --prefetch-next-layer
```

The commands in this section keep the original benchmark prompt for
reproducibility. Use fresh processes and reverse the order on repeat. Check that `token_ids`
and `checkpoint_bytes` match. Compare `ttft_s`, `decoder_wait_s`,
`decoder_compute_s`, and `peak_rss_bytes`. The decoder metrics exclude
startup, tokenization and output projection; they do not sum to TTFT.
`prefetched_ready` counts layers ready when requested. The fixture
checks equal ranges and simulates a 404 on a prefetched layer.

Recommended profile:

```sh
OMP_NUM_THREADS=4 python engine.py generate --prompt "Quanto é dois mais dois?" --http-workers 8 --prefetch-next-layer --prefetch-depth 6 --prefetch-mib 1152 --decoder-page-mib 192 --head-page-rows 16384 --overlap-startup --embedding-mode merged --prefetch-auxiliary --progress
```

Recent first-token runs took 3 min 41 s to 3 min 58 s at 2.02–2.06 GiB peak RSS.
A candidate clocked 3 min 30 s once and 3 min 51 s on repeat, so it was not
adopted. The pinned source needs one header request; custom origins use
two. The queue defaults to a 640 MiB cap. A four-layer, 640 MiB profile
with 128 MiB pages and an 8,192-row output page peaked at 1.28 GiB and
produced the same first token. `--prefetch-auxiliary` overlaps contiguous
auxiliary weights with embeddings, reserving up to 64 MiB within the same
budget and sharing the HTTP pool. See [the measurements](MEASUREMENTS.md).

## Hybrid BF16: keep a subset locally

Use the same page layout for warmup and inference:

```sh
pages=(--http-workers 8 --decoder-page-mib 192 --head-page-rows 16384 --overlap-startup)
python engine.py warm --cache-dir .weights-cache --cache-mib 4430 "${pages[@]}" --progress
OMP_NUM_THREADS=4 python engine.py generate --prompt "Quanto é dois mais dois?" --cache-dir .weights-cache "${pages[@]}" \
  --prefetch-next-layer --prefetch-depth 6 --prefetch-mib 1152 --embedding-mode merged \
  --prefetch-auxiliary --progress
```

The approximately 4.65 GB limit is a ceiling, not a target. The engine
selects complete pages, prioritizing the output projection and then decoder
pages. Compare that budget to the roughly 9.29 GB read for text generation,
not to the entire multimodal checkpoint. The manifest stores a SHA-256 per
range, checked when a cached page is used. A missing or damaged block falls
back to the pinned origin and must match the recorded hash. Inference does
not rewrite the cache. The local manifest is not an independent signature.
Use a new directory for a different page layout or budget.

`checkpoint_bytes` and `range_requests` count only the web source.
`local_checkpoint_bytes`, `local_range_reads`, and `local_cache_fallbacks`
describe local reads.

The official hybrid run installed **4,530,278,944 bytes** in 41 blocks with a
4,329 MiB cap. It read the same local blocks and fetched **4,759,177,228 bytes**
over 59 HTTP requests. The first token was `Do` (ID **6294**) in **155.34 s**,
the same ID as the web-only test, with no local fallback. Weight traffic
during generation was **48.77% lower** after warmup, excluding metadata and
tokenizer. The VM stored its cache on a RAM-backed filesystem, not the
desktop SSD. [Raw data](benchmarks/bf16-hybrid.json).
