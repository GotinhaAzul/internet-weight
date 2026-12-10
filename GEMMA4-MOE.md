# Gemma 4 26B-A4B BF16: web-hosted expert weights

The CLI reads the two shards of the [pinned official checkpoint](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52)
using HTTP Range, without assembling or persisting the checkpoint. The
dense weights are still required; for each MoE layer the router determines
which expert rows to fetch for the current batch. See the
[persistent server](GEMMA4-SERVER.md) to keep a cache across requests.

## Reproduce a cold CPU run

Use a fresh output directory because the trace refuses to overwrite files.

```sh
python -m pip install -r requirements.txt 'httpx[http2,socks]==0.28.1'
mkdir -p run-moe
IW_TELEMETRY=1 OMP_NUM_THREADS=4 python -u engine.py generate \
  --moe --moe-http2 --raw-prompt --prompt Hello --max-new-tokens 1 \
  --threads 4 --http-workers 8 --overlap-startup --prefetch-next-layer \
  --prefetch-depth 3 --decoder-page-mib 192 --head-page-rows 16384 --progress \
  --trace-jsonl run-moe/trace.jsonl \
  >run-moe/stdout.txt 2>run-moe/stderr.jsonl
python validate_moe_trace.py run-moe/trace.jsonl run-moe/summary.json
```

Raw `Hello` reduces this proof to one input position. It does not measure
long prompts, answer quality, or sustained chat. Longer prompts can select
more experts per layer. The trace contains shard ranges, latency, routing
and counters, but not signed CDN URLs. JSON metrics describe weight payload,
not TCP/TLS, metadata or redirects. The small-model integration test
(`python test_moe.py`) compares against resident Transformers and verifies
that no unselected expert ranges were requested.

## First-token optimizations

Pinned headers are fetched in parallel, one range per shard. A rolling
expert page queue preserves BF16 accumulation order. Optional RAM
prefetch of the output projection bounds its payload, not total process RSS.
All valid profiles below generated the same token and reconciled 480 expert ranges.

| Profile | Time to first token | Peak process RAM | Output projection wait |
| --- | ---: | ---: | ---: |
| `baseline` | 198.99 s | 1.61 GiB | 27.27 s |
| `pipeline-8` | 178.37 s | 2.15 GiB | 13.83 s |
| `pipeline-12` | 211.58 s | 2.24 GiB | 23.72 s |
| `light-8` | 181.35 s | 1.59 GiB | 27.28 s |

Twelve workers did not improve this session: dense-weight wait increased
from 21.16 to 52.50 s even though expert wait fell. The historical run of
151.98 s was on a different session and is not directly comparable.

```sh
python bench_moe.py results-moe baseline pipeline-8 pipeline-12 light-8
```

[Cold-run data](benchmarks/gemma4-moe-cold.json).

## Measure decode

```sh
mkdir -p .tmp .hf .cache
TMPDIR="$PWD/.tmp" HF_HOME="$PWD/.hf" XDG_CACHE_HOME="$PWD/.cache" \
  python bench_moe.py results-decode --tokens 3 light-8 decode-common
python validate_moe_trace.py results-decode/02-decode-common/trace.jsonl results-decode/verified.json
```

`decode_tokens_s` excludes the first token; it is null for one-token runs.
The trace separates total shard size, HTTP weight bytes, and cache reads.
`--moe-common-cache-mib 4608` caps common weight payload at 4.5 GiB. The
separate `--ram-cache-mib` budget is for experts. Both caches are temporary
and exclude KV, work buffers, Python and PyTorch. Use
`decode-common-experts` to add a 1 GiB expert cache.
`decode-common-experts-full` adds 2.75 GiB and needs extra headroom.
Use the same prompt and output limit across runs; vary the prompt separately.

## Official results (BF16, CPU)

Raw `Hello`, three output tokens, all ID 9259. Separate processes on
cloud AMD EPYC 9V74 with four compute threads and eight HTTP workers.
No weight file was written. GB measures accepted weight payload; GiB measures RSS.

| Profile | First token | Decode intervals | Decode tok/s | GB per interval | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| No cache* | 319.6 s | 282.6 / 160.8 s | 0.0045 | 7.65 / 7.65 | 1.64 GiB |
| Common weights only* | 295.9 s | 90.3 / 91.5 s | 0.0110 | 2.85 / 2.85 | 5.32 GiB |
| 4.5 GiB common + 1 GiB experts | 176.6 s | 39.9 / 39.4 s | 0.0252 | 1.78 / 1.80 | 6.22 GiB |
| 2.75 GiB common + 2.75 GiB experts (two projection pages) | 241.8 s | 112.1 / 157.0 s | 0.0074 | 1.89 / 1.93 | 6.27 GiB |

*The two exploratory runs overlapped on the network, so the time delta is
not causal. The common-only run finished the trace but failed to format its
final CLI summary; this was fixed before the subsequent sequential runs.
The second token reused all earlier experts, the third reused 98.75% of
the second token's expert bytes. This is not representative of diverse prompts.

A larger configuration was killed before emitting a token. With 5.5 GiB of
cache favoring experts, eight simultaneous output pages also caused a kill.
`--moe-head-inflight 2` narrows that window without reducing expert workers.

[Decode data](benchmarks/gemma4-moe-decode.json).
