# internet-weight

**Stream the weights from the web. Generate the tokens on your own machine.**

Can a model generate text without fitting entirely in RAM? In this experiment,
**Qwen4-35B-A3B** generated four tokens on a CPU without loading the whole
model into RAM or writing a weight file to disk.

> **This is a proof of concept, not a replacement for SSD streaming.**
> If you can store the model locally, prefer an SSD: it works offline and
> avoids network latency, connection failures, and server rate limits.

## How it works

1. Keep the shared weights and other always-needed blocks in RAM.
2. At each paged layer, Qwen picks which specialized parts of the model
   (the *experts*) to use. For a cache miss, the runtime requests the needed
   byte ranges over HTTP and keeps the fetched weights in a bounded RAM cache.
3. The CPU uses those weights to generate tokens locally. The host serves
   model bytes, not model responses. It can still see which ranges were requested.

## What we measured

| Qwen4-35B-A3B IQ2_S, CPU on a Linux VM | Result |
| --- | --- |
| Estimated peak memory | **5.33 GiB** (5.72 GB) |
| From pressing **R** to first token | **2 min 54 s** |
| After the first token | **18.5 s per token**, on average |
| Prompt → four generated tokens | `The capital of France is` → ` Paris. The capital` |
| Weight file on disk or swap | Neither |

This was a short run with a 256-token context. It was **not fast enough for chat**
and was **not tested on a physical machine with 6 GB of RAM**.

[Reproduce the Qwen demo and see the run data](experiments/qwen4-web/README.md) ·
[Other backends and Gemma experiments](GUIDE.md)
