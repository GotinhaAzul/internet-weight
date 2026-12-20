# internet-weight

**Stream the weights from the web. Generate the tokens on your own machine.**

`internet-weight` explores where model weights can live: on SSD, in RAM, or
on the web. The host serves model bytes; inference and prompts stay local.
In one Linux CPU demo, an **83.62 GB** checkpoint produced a single token
with **5.34 GB estimated peak memory** and no weight file on disk. It took
**4 min 30 s**.

[Quick start](#quick-start) · [Choose a mode](#choose-a-mode) · [Results](#results) · [How it works](#how-it-works)

> **Research prototype, not a replacement for SSD streaming.** If you can
> store the weights locally, start there: SSD works offline and avoids
> HTTP latency, failures, and rate limits.

## Quick start

From a local checkout, list the available recipes without downloading weights:

```sh
python3 iw.py recipes
```

Already have a GGUF? Follow the [Linux backend setup](GUIDE.md#get-started-on-linux),
then try a short offline generation:

```sh
python3 iw.py recipe local-gguf --path /models/model.gguf
```

See [Recipes](RECIPES.md) for prerequisites, flags, and verified setups.

## Choose a mode

| If you want to… | Start here |
| --- | --- |
| Use a GGUF you already downloaded | [Local GGUF](GUIDE.md#run-a-local-gguf). Map the file from SSD; GPU offload depends on the backend. |
| Chat locally without a saved weight file | [Gemma 4 E2B Web Chat](WEB-CHAT.md). Download the entire 2.84 GB GGUF into RAM once per server start; no per-token HTTP reads. |
| Keep only part of a checkpoint locally | [Gemma 4 E4B BF16: Disk + Web](GUIDE.md#try-disk--web-with-gemma). Check RAM, then a prepared local cache, then HTTP for missing blocks. |
| Try exact expert paging with an SSD cache | [Gemma 4 26B Q4 hybrid](experiments/gemma26-hybrid/README.md). CPU-only; [recorded full-model runs](experiments/gemma26-hybrid/RESULTS-2026-12-13.md), not a chat preset. |
| Reproduce the no-weight-file Qwen demos | [Qwen4 35B](experiments/qwen4-web/README.md) or [Qwen3.8 Flash-Next 177B](experiments/qwen3.8-flash-next/README.md). Feasibility runs, not chat presets. |
| Reproduce the NemoChonk Nano web demo | [NemoChonk Nano 95B](experiments/nemochonk-web/README.md). CPU-only, no on-disk weights; not a chat preset. |

## Results

### Qwen: generation without a local weight file

| Recorded Linux CPU run | Checkpoint | Estimated peak memory | First token |
| --- | ---: | ---: | ---: |
| [Qwen4-35B-A3B · IQ2_S](experiments/qwen4-web/README.md) | 13.39 GB main GGUF¹ | 5.72 GB (5.33 GiB) | 2 min 54 s² |
| [Qwen3.8 Flash-Next 177B · IQ3_S](experiments/qwen3.8-flash-next/README.md) | 83.62 GB | 5.34 GB (4.98 GiB) | 4 min 30 s³ |

1. The 35B run also used a separate remote BF16 n-gram table.
2. Measured from pressing **R**. It generated four tokens, averaging
   **18.5 s/token** over the three steps after the first.
3. Measured from launcher start. It generated one token; sustained speed
   was not measured. The VM had **9.7 GiB** of host RAM.

Both used a 256-token context, with no swap or weight file on disk. These
were separate short runs with different timing boundaries, **not a
head-to-head benchmark** or proof of operation on a physical 6 GB machine.
Memory figures are run estimates, not whole-system requirements.

### Gemma: less web traffic when the cache is already warm

![Gemma 4 E4B BF16 weight traffic: 9.29 GB web-only vs. 4.76 GB hybrid after warmup](docs/results/weight-traffic.svg)

Same checkpoint, prompt, and first token (ID `6294`). The hybrid run
prepared **4.53 GB** of cached weights separately, on a RAM-backed
filesystem in the VM. The chart counts only checkpoint bytes fetched over
HTTP during generation, not metadata. Preparation plus the first generation
fetched the same **9.29 GB** of checkpoint bytes as the web-only run. It
does not show SSD throughput or sustained chat speed.

[Web-only measurements](MEASUREMENTS.md#official-first-token-runs) ·
[Web-only JSON](benchmarks/bf16-frontier.json) ·
[Hybrid JSON](benchmarks/bf16-hybrid.json)

### Gemma 4 26B Q4: exact expert paging with an SSD cache

Two recorded Ryzen 5 5500 CPU runs kept roughly 75% of the checkpoint on
SSD and fetched missing ranges over HTTPS. Both generated four tokens.

| RAM cache cap | First token **after preparation** | HTTPS during generation |
| --- | ---: | ---: |
| 512 MiB | 279.3 s | 1.30 GB |
| 1,024 MiB | 251.7 s | 1.03 GB |

The times exclude preparing the SSD cache. These are recorded runs, not a
controlled speed comparison or a full-model parity test against local
inference. [Run notes, setup differences, and traces](experiments/gemma26-hybrid/RESULTS-2026-12-13.md).

### NemoChonk Nano 95B: less web traffic with a per-layer expert cache

A CPU-only VM ran the 26.76 GB UD-IQ2_XXS checkpoint without swap or a
weight file on disk. Both runs used the same 256 MiB expert cache budget.

| Cache policy | Generation after first token | HTTP weight bytes per decode step |
| --- | ---: | ---: |
| Global LRU | 0.0424 tok/s | 455.15 MB |
| Per-layer retention | **0.0604 tok/s** | **317.56 MB** |

Per-layer retention fetched about **30% fewer bytes**. The complete output
and all 252 observed routing decisions matched. This was one short A/B run
with eight decode steps per policy: **16.55 s per step** even with retention,
well below interactive chat speed.

[A/B setup, raw traces, and limits](experiments/nemochonk-web/CHAT-SPEED.md).

## How it works

In the Qwen and NemoChonk **expert-paging** demos, the model keeps fixed weights in RAM.
When the router picks an expert, the runtime uses already-cached bytes
or requests the missing range. The CPU computes the next token.

```mermaid
flowchart TD
    A["Local CPU selects experts"] --> B{"Requested expert in RAM?"}
    B -->|Yes| C["Compute locally"]
    B -->|No| D["Fetch missing byte range over HTTP"]
    D --> E["Store in a bounded RAM cache"]
    E --> C
```

The weight host can still see which ranges were requested. This diagram
describes expert paging, not a universal SSD/RAM/VRAM/web policy. The
[Qwen4 remote n-gram patch](qwen4-ple-web/README.md) and the separate
[Qwen3.8 FN prototype](https://github.com/GotinhaAzul/internet-weight/pull/5)
keep the core local and fetch lookup data, rather than fetching missing
experts.

[Backend guide and fixture results](GUIDE.md) ·
[Gemma BF16 repro](EXPERIMENT.md) · [All launch recipes](RECIPES.md)
