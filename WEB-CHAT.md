# Local chat with web-sourced weights

There are two distinct modes:

- **Chat:** parallel download of a [pinned Gemma 4 E2B Q4_0 GGUF](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/blob/2a8538c2e2d4687953a86c422c7c623cfd022880/gemma-4-E2B-it-Q4_0.gguf).
  It verifies size and SHA-256 and hands a sealed Linux memory file (memfd)
  to `llama-server`. All **2.84 GB** stay in RAM until shutdown; there are
  no per-token weight reads from the network. Swap must already be disabled.
- **Experimental overflow:** [Gemma 4 26B BF16](GEMMA4-SERVER.md)
  keeps only part of its weights resident and fetches misses from the web.
  It has not reached usable chat speed.

## Run on Linux

Use a [llama.cpp build](https://github.com/ggml-org/llama.cpp/releases)
that supports Gemma 4. The measured build was `llama-server` b13046
(`90cbf22e9`), x86-64 CPU. Omit `--backend` if it's on your `PATH`.

```sh
python3 serve_web_chat.py --backend /path/llama-server --port 8080
```

The OpenAI-compatible chat endpoint binds only to `127.0.0.1`. It uses
text only, one slot, a 2,048-token window, and four threads; reasoning was
disabled for the visible-response measurements.

```sh
curl -sN http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma-web-chat","messages":[{"role":"user","content":"Explain a durable queue in three steps."}],"stream":true}'
```

Keep the server running across turns and send the history in `messages`.
Closing the server drops the weights; restarting downloads them again.
The default is four readers with 64 MiB ranges. `--ranges 1` selects
resumable sequential reads.

## Reproduce and interpret the benchmark

```sh
python3 test_web_gguf.py
python3 bench_web_chat.py .tmp/chat-benchmark --backend /path/llama-server
```

The integration test checks that out-of-order ranges reconstruct the model
and that corrupted HTTP 206 content never reaches the backend. The
benchmark preserves its original Portuguese inputs for reproducibility.
SSE time to first visible text is measured from POST, separately from
download and server startup. The monitor aborts at 4.5 GB RSS or on swap.
Before mmap, the known 2.84 GB allocation is not part of the Python loader's
RSS, so the budget considers it separately. This is not a test in a 6 GB VM.

CPU: AMD EPYC 9V74, four threads, no GPU, 2,048-token window.
Two turns; the second included history. These are **E2B Q4_0** results,
not 26B results.

| Run | Startup | Peak process RAM | Turn 1 / 2 to first text | Prefill tok/s | Decode tok/s | p95 chunk interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 readers, 64 tokens | 199.2 s | 4.08 GB | 0.309 / 0.411 s | 222.6 / 297.2 | 20.2 / 20.2 | 56.0 / 57.8 ms |
| 8 readers, 128 tokens | 99.6 s | 4.08 GB | 0.235 / 0.587 s | 296.6 / 315.3 | 21.4 / 20.8 | 54.0 / 53.2 ms |

These runs do not isolate the effect of HTTP concurrency; the first shared
some bandwidth with another test. Prefill excludes reused KV tokens.
The p95 measures visible chunks, not all model token intervals. The
separate arithmetic check produced `4`. [Raw data](benchmarks/gemma4-web-chat.json).

## Larger models: hypotheses, not benchmark results

- The [E4B Q4 GGUF](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF/blob/8903cb408c7df39cde2ed15fac397e6d7be92951/gemma-4-E4B-it-Q4_0.gguf)
  has a 1.585 GB per-layer embeddings table with 6,048-byte rows and
  about 3.005 GB outside it. Paging those rows could reduce RAM need, but
  the remote reader, page hashes, caching and p95 miss latency are untested
  for this chat backend. Row offsets can leak information to the weight host.
- The [26B Q4_0 GGUF](https://huggingface.co/ggml-org/gemma-4-26B-A4B-it-GGUF/tree/main)
  is about 14.6 GB. At 1 Gbps, 5 tok/s leaves at most 25 MB of network
  payload per token even before latency and compute. As a separate
  comparison, [edgeMoE](https://github.com/supastishn/edgeMoE#gemma-4-26b-a4b-q4_k_m-170-gb)
  reported 144 MiB per token at 4.1 tok/s with a 4,000 MiB cache from
  **local flash**, not over the web or under a 6 GB limit.
