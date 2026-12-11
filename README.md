# internet-weight

**Stream the weights from the web. Generate the tokens on your own machine.**

Can a model generate text without fitting entirely in RAM?
Two CPU experiments streamed weights from the web without loading a whole
checkpoint into RAM or writing model weights to disk.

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

| Linux CPU VM | Qwen4-35B-A3B IQ2_S | Qwen3.8 Flash-Next 177B IQ3_S |
| --- | --- | --- |
| Estimated peak memory | **5.72 GB** (5.33 GiB) | **5.34 GB** (4.98 GiB) |
| Time to first token | **2 min 54 s** from pressing **R** | **4 min 30 s** from launcher start |
| Generated tokens | Four; **18.5 s/token** after the first | One; sustained speed not measured |
| Weight file on disk or swap | Neither | Neither |

These are separate short runs with a 256-token context, not a controlled
head-to-head comparison. The estimates exclude unrelated system memory.
Neither was run on a physical 6 GB machine or demonstrated usable chat speed.

[35B demo and reproduction](experiments/qwen4-web/README.md) ·
[177B demo and reproduction](experiments/qwen3.8-flash-next/README.md) ·
[Other backends and Gemma experiments](GUIDE.md)
