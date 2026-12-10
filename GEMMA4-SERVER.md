# Serve Gemma 4 26B-A4B BF16 with web-hosted weights

The process loads metadata and model structure once and reuses a bounded
RAM weight cache. Misses fetch HTTP ranges from Hugging Face. Each request
starts with a fresh context and KV cache; only the weights carry over.

## Run

From the repository root on Linux, with the [Gemma MoE dependencies](GEMMA4-MOE.md):

```sh
mkdir -p .tmp .hf .cache
TMPDIR="$PWD/.tmp" HF_HOME="$PWD/.hf" XDG_CACHE_HOME="$PWD/.cache" \
  OMP_NUM_THREADS=4 python -u serve_moe.py --port 8080
```

The server binds only to `127.0.0.1`. It handles one inference at a time and
returns HTTP 503 when busy. It is neither a public service nor an OpenAI-compatible API.

```sh
curl -s http://127.0.0.1:8080/health
curl -sN http://127.0.0.1:8080/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Hello","raw_prompt":true,"max_new_tokens":2,"stream":true}'
```

The NDJSON stream emits `token` events and a final `done` with text and metrics.
Without `stream`, the response is one JSON object. Omit `raw_prompt` to use
the chat template. After an inference error the server requires a restart
instead of reusing potentially incomplete state.

The **2.5 GiB** payload budget is split into 1,408 MiB for output projection,
640 MiB for other shared weights, and 512 MiB for experts. This is not total
RSS. Account for buffers, KV, dependencies, and the OS. The projection is
used on every token and has its own cache and read window. Its default
page is 8,192 rows; a failed direct read is followed by fresh URL resolution.

## Benchmark

```sh
python bench_serve_moe.py .tmp/server-6gb
python verify_serve_moe.py .tmp/server-6gb
```

The benchmark starts a new process, sends two requests to the same PID,
and checks kernel RSS, failing above 4.5 GB or on observing swap. The
remaining 1.5 GB is an intended system budget, not a test in a 6 GB VM.
Client TTFT starts at the POST. Prefill covers the first model call;
decode excludes the first generated token. Weight HTTP bytes exclude TCP/TLS
and incomplete retries. A cache hit counts each reuse, not extra resident RAM.

| Request | Client TTFT | Prefill | Prefill tok/s | Decode tok/s | HTTP payload | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold, empty cache | 182.3 s | 182.2 s | 0.0055 | 0.0097 | 12.62 GB | 285.7 s |
| Warm, same process | 90.3 s | 90.3 s | 0.0111 | 0.0106 | 9.94 GB | 184.8 s |

Pinned official BF16 checkpoint, cloud CPU, four compute threads, eight
HTTP workers. Each request used raw `Hello` and yielded two tokens,
both ID 9259. Startup was **21.6 s** separately. Peak RSS was **4.00 GB
(3.72 GiB)**, without swap or a weight file, and the cache retained
**2.491 GiB**. The second request transferred **21.2% less**; projection
reads reused 2.95 GB of payload across tokens. The verifier reconciled
ranges against routes and tokens; disabling the projection cache failed
the reduced fixture's warm traffic check. This is a short run, not chat speed.

[Structured data](benchmarks/gemma4-moe-server-6gb.json).
