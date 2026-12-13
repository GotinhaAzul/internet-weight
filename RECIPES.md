# Run a recipe

Pick an existing path without learning the engine flags:

```sh
python3 iw.py recipes
python3 iw.py recipe local-gguf --path /models/model.gguf
python3 iw.py recipe gemma-e2b-web-chat --backend /path/to/llama-server
```

Existing recipes do not install a runtime, turn swap off, or silently switch
an offline recipe to the web. The explicit Gemma 26B Q4 installer below is
the exception for runtime setup. An explicitly web-named
recipe may transfer several GB. The server recipes bind to loopback;
use `--port` if 8080 is already occupied. Add `--plan` to inspect the
command without downloading weights or starting inference. For generic
GGUF, start with [the pinned backend setup](GUIDE.md#get-started-on-linux).
CPU/GPU placement is separate from the origin of the weights.

## Gemma 4 26B Q4: install and generate

On Linux x86-64 with Python 3.12+:

```sh
python3 iw.py recipe gemma-26b-q4 --plan
python3 iw.py recipe gemma-26b-q4
```

The second command installs the pinned llama.cpp binary and the
[Gemma 4 26B Q4_0 GGUF](https://huggingface.co/ggml-org/gemma-4-26B-A4B-it-GGUF/blob/9cf8c8db0f83fb4582f15381f8fb1a7c1b0b9ca2/gemma-4-26B-A4B-it-Q4_0.gguf),
verifies SHA-256 and runs a short local generation. Reserve at least **18 GB**
free to allow for the model (14.62 GB) and runtime. Use `--dir /path/on/ssd`
to choose a different location. CPU works without a GPU; NVIDIA CUDA
requires an existing compatible driver. Use `--device cpu` to force CPU or
`--device cuda` to require GPU detection. No sudo or Python package
installation is needed. Rerun the same command to resume an interrupted
download, or add `--offline` after completing the first run.

```sh
python3 iw.py recipe gemma-26b-q4 --stage-gib 7
```

This only stages up to 7 GiB in a resumable partial file. It **does not**
generate on partial weights. Rerun without `--stage-gib` (same `--dir`) to
finish. During generation, this path reads the complete local GGUF via
the OS page cache and can offload to VRAM. It has **no HTTP weight misses**:
this installer has no streaming mode. There is a separate experimental
[CPU hybrid pager](experiments/gemma26-hybrid/README.md), without VRAM support. The pinned download/header and the installation flow with a small real
GGUF were tested on Linux CPU; the full 26B run and GPU placement were not
validated here.

For the experimental CPU-only 26B split with 75% on SSD and on-demand
web misses, see [Gemma 26B Q4 hybrid](experiments/gemma26-hybrid/README.md#prefetch-75-stream-the-rest).
It is separate from the full local installer.

## Disk + web

For [Gemma BF16 dependencies](EXPERIMENT.md#run-on-linux), activate the
environment containing PyTorch and Transformers before running this.
Prepare once, then reuse the cache. The app still needs network access for
startup metadata and cache misses.

```sh
python3 iw.py recipe gemma-e4b-bf16-hybrid --prepare
python3 iw.py recipe gemma-e4b-bf16-hybrid
```

Use `--cache-mib` with `--prepare` to lower its 4,430 MiB disk budget. Use a
different `--path` for a different cache budget and pass the same path when
running. `--ram-mib` limits only the RAM weight cache, not total process RAM.

## What each recipe uses

| Command suffix after `python3 iw.py recipe` | What to supply | Evidence and limits |
| --- | --- | --- |
| `local-gguf --path FILE` | Local GGUF; optional `--compute gpu` with compatible build | [Local setup](GUIDE.md#run-a-local-gguf), CPU verified; no GPU claim |
| `ram-gguf --path FILE` | Local GGUF; enough free host memory | CPU smoke verified; no network source |
| `gemma-e2b-web-chat --backend FILE` | Compatible llama-server, free RAM, no swap | [Two-turn real GPU-free run](WEB-CHAT.md); the whole pinned E2B GGUF stays in RAM |
| `gemma-e4b-q4-web` | Compatible llama-completion, enough RAM for the full shard | [Q4 staged-load recipe](GUIDE.md#gemma-4-e4b-q4-and-hybrid-bf16), not per-token paging |
| `gemma-e4b-bf16-disk --path DIR` | Complete local BF16 checkpoint, PyTorch environment | [Offline procedure](EXPERIMENT.md#optional-local-reference); reduced parity check is not a full model |
| `gemma-e4b-bf16-web` | PyTorch environment and network | [Real first-token baseline](MEASUREMENTS.md#official-first-token-runs) |
| `gemma-e4b-bf16-hybrid` | PyTorch environment and a prepared cache | [Real CPU run and reduced parity fixture](EXPERIMENT.md#hybrid-bf16-keep-a-subset-locally) |
| `qwen4-ple-web --path FILE` | Compatible local Qwen4 GGUF and patched backend | [Reduced graph parity](qwen4-ple-web/README.md#verified); only PLE is remote |
| `qwen4-35b-web --backend FILE` | [Pinned Qwen4 build and headers](experiments/qwen4-web/README.md); use `--include DIR` if elsewhere | Original IQ2_S recorded run, not chat-speed |
| `qwen38-177b-web --backend FILE` | [Pinned b13046 CPU backend](experiments/qwen3.8-flash-next/README.md) | Original IQ3_S recorded run, not chat-speed |
| `gemma-26b-q4` | Linux x86-64, Python 3.12+, disk space; NVIDIA driver only for CUDA | Installer verified with a smaller model; no HTTP during generation |
| `gemma-26b-q4-hybrid` | Linux x86-64, Python 3.12+, C compiler and bounded cache | [Experimental CPU-only native pager](experiments/gemma26-hybrid/README.md); no chat-speed claim |
| `gemma-26b-web-server` | [MoE dependencies](GEMMA4-MOE.md) and network | [Historic real runs](GEMMA4-SERVER.md); slow experimental backend, not OpenAI compatible |

The two Qwen expert demos are separate proof-of-concept recipes. They compile
their preload hook locally before opening their pinned checkpoint and keep the
existing memory/swap guards. They are not a GPU recommendation. The
[177B PLE-only draft](https://github.com/GotinhaAzul/internet-weight/pull/5)
is not included as a general-purpose recipe; complete 177B hybrid performance
and GPU parity have not been shown.
