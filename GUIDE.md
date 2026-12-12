# Guide to the other backends

For the Qwen experiment that pages experts from the web, see the
[recorded demo guide](experiments/qwen4-web/README.md). For chat with a
smaller model that fits in RAM, see [Gemma 4 E2B Web Chat](WEB-CHAT.md).

## Get started on Linux

Install Git, a C/C++ compiler, CMake, libcurl development headers 7.85 or
later, and Python 3 with curses. For the regular llama.cpp backend, build once
and supply a local GGUF:

```sh
bash build_llama.sh cpu              # or cuda, hip, vulkan, metal
python3 iw.py
```

The terminal UI defaults to **llama.cpp / disk / CPU**. Choose a GGUF or
pass `--path /path/to/model.gguf`. Use arrows and Enter to edit, **R** to run,
**L** to switch between output and logs, **D** for the full-screen dashboard,
**PgUp/PgDn** to scroll, **Esc** to cancel, and **Q** to quit. **Ctrl+U** clears
the field being edited.

The dashboard shows the current phase, elapsed time, network throughput,
time to first token, token rate, and available CPU, RAM, disk I/O and VRAM
measurements. PyTorch reports peak process VRAM; llama.cpp reports global GPU
VRAM. In Web → RAM mode, the ETA uses the GGUF size. While generating, it
estimates time to the configured token limit, not necessarily the actual end
of the response. Cold BF16 paging has no first-token ETA.

If you already built the backend, rerun `bash build_llama.sh` with the same
backend to add native telemetry without replacing your checkout.
`python3 smoke_test.py --dashboard` exercises the real terminal against a
local HTTP fixture from the Gemma virtual environment.

| Backend | Disk | RAM | Web |
| --- | --- | --- | --- |
| llama.cpp | Memory-mapped GGUF | Resident GGUF | Qwen4: local main GGUF and remote BF16 n-gram table |
| Gemma 4 E4B Q4 | Memory-mapped Q4 GGUF | Resident Q4 GGUF | Verify and stage the entire Q4_0 GGUF in RAM before inference |
| Gemma 4 E4B BF16 | Local safetensors and metadata | Bounded cache above disk, web, or hybrid | On-demand HTTP weights, with an optional partial disk cache |

CPU/GPU and the weight source are independent. With remote Qwen PLE,
`--backbone ram` keeps the main GGUF resident instead of mapping it from
disk. llama.cpp exposes GPU layer offload, CPU expert placement, and a VRAM
expert-cache size. The Gemma BF16 backend needs [PyTorch and the other
dependencies](requirements.txt); for GPU, install a BF16-capable build.
The launcher can try `.venv/bin/python` if the current interpreter lacks
dependencies. GPU was not validated in the test VM; a requested but
unavailable GPU backend does not silently fall back to CPU.

### Run a local GGUF

After the [Linux setup](#get-started-on-linux), start with the file you
already have. Disk mode maps the GGUF from SSD; Linux can keep recently
used pages in RAM. CPU is the default.

```sh
python3 iw.py run --path /models/model.gguf --source disk --prompt "Reply with one short sentence." --tokens 16
```

For a supported GPU build, add `--compute gpu --gpu-layers auto`.
GPU placement is independent of where the weights are stored. Local mode
does not fall back to web weights when the model does not fit. For a split
checkpoint, keep all required shards together and point to the first one.

### Try Disk + Web with Gemma

This is the **Gemma 4 E4B BF16** backend, not the Q4 GGUF model and not
Qwen. Follow the [BF16 dependency setup](EXPERIMENT.md), then run these
from the repository root:

```sh
python3 iw.py warm --model gemma --source hybrid --path .weights-cache --cache-mib 4430
python3 iw.py run --model gemma --source hybrid --path .weights-cache --ram-mib 512 --prompt "Reply with one short sentence." --tokens 16
```

The first command downloads and saves a partial cache (up to 4,430 MiB of
weight data). The second uses a separate optional RAM cache, checks disk
next, and fetches weight blocks that are missing or invalid from HTTP.
That RAM limit applies to the weight cache only, not overall RAM use.
Startup may still need metadata from the network, and normal inference
does not automatically expand the persistent cache. For a fully offline
run, use a complete local checkpoint instead.

In the TUI: choose **Gemma 4 E4B BF16** and **Disk + Web**, set the same
cache path, press **W** once to prepare it, then **R** to generate.
The dashboard (**D**) shows the traffic and memory readings.
See [what the fixture validated](#evidence-and-limits) before assuming
the same throughput will hold for your hardware.

### Examples

```sh
# Local GGUF on CPU
python3 iw.py run --source disk --path /models/my-model.gguf --prompt 'Hi' --tokens 32

# Local Qwen4 main GGUF with a remote n-gram table
python3 iw.py --source web --path /models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf

# Gemma 4 E4B Q4_0 from the web into RAM on Linux
python3 iw.py --model gemma-q4 --source web

# Local Gemma 4 E4B Q4 GGUF, offline
python3 iw.py --model gemma-q4 --source disk --path /models/gemma-4-E4B-it-Q4_0.gguf

# Remote Gemma BF16 with up to 512 MiB of RAM cache
python3 iw.py --model gemma --source web --ram-mib 512

# Offline Gemma: checkpoint, configuration, tokenizer, and template
python3 iw.py --model gemma --source disk --path /models/gemma-4-E4B-it
```

### Gemma 4 E4B Q4 and hybrid BF16

The [ggml-org Q4_0 preset](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF/blob/51db8454ac67b58ed848e54d4111be2ad16ba4bf/gemma-4-E4B-it-Q4_0.gguf)
stages all **4.59 GB** in RAM and verifies SHA-256 before inference. Allow
around 5 GiB free to start, more for longer contexts. The OS can still use
swap in this mode. This is not BF16 paging, and each new run downloads again.
`python3 test_web_gguf.py` checks resume and integrity failure with a local server.

For hybrid BF16, use the same page layout for warmup and inference.
Select **Disk + Web**, set a cache folder, and press **W**. The default limit
is 4,430 MiB. The equivalent command is
`python3 iw.py warm --model gemma --source hybrid --path .weights-cache --cache-mib 4430`.
The separate RAM cache does not persist across process exits. Leave room
for the KV cache, work buffers, and the OS.

### Evidence and limits

The reduced Qwen fixture produced **640 bit-identical logits** with local
and remote PLE. The [optional relay](qwen4-ple-web/README.md#optional-relay)
served 47 intervals in **7 HTTP requests**. In the reduced Gemma fixture,
RAM caching cut requests from **28 to 14** without changing tokens; disk
plus RAM made no requests to the origin. These are integration checks,
not full IQ4_XS or GPU performance results.

See the [BF16 recipe](EXPERIMENT.md), [BF16 measurements](MEASUREMENTS.md),
and [remote PLE patch](qwen4-ple-web/README.md). Use
`IW_TELEMETRY=1 python3 iw.py run …` for JSON events without the dashboard.
For A/B tests, hold the prompt, context, precision, and offload settings fixed.
