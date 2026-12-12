# internet-weight

**Stream the weights from the web. Generate the tokens on your own machine.**

Can a model generate text without fitting entirely in RAM?
Two CPU experiments streamed weights from the web without loading a whole
checkpoint into RAM or writing model weights to disk.

> **This is a proof of concept, not a replacement for SSD streaming.**
> If you can store the model locally, prefer an SSD: it works offline and
> avoids network latency, connection failures, and server rate limits.

## Start here: local, hybrid, or web

Run `python3 iw.py recipes` to list the [named launch recipes](RECIPES.md).

| What you want | Use this |
| --- | --- |
| **Run a GGUF you already downloaded** | [Local GGUF](GUIDE.md#run-a-local-gguf). Keep the file on SSD and, if your backend supports it, offload layers to the GPU. No web weights. |
| **Use disk and RAM first, fetch missing weight blocks** | [Gemma 4 E4B BF16: Disk + Web](GUIDE.md#try-disk--web-with-gemma). The weight lookup checks RAM, then a partial disk cache, then HTTP. Start on CPU; the reduced integration test is not a GPU benchmark. |
| **Reproduce the 177B video** | [Qwen3.8 Flash-Next 177B experiment](experiments/qwen3.8-flash-next/README.md). This is the slow web-streaming proof of concept, not a chat preset. |

**Not yet:** an automatic SSD/RAM/VRAM/web policy for arbitrary models. Qwen
trials choose the data source explicitly. The separate [Qwen3.8 FN
prototype](https://github.com/GotinhaAzul/internet-weight/pull/5) keeps the
core local and fetches only PLE lookup data from a trusted remote host.
It does not fall back to the web for missing experts.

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
