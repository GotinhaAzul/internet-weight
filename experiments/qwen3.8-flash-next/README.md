# Qwen3.8 Flash-Next 177B: one token from web-streamed weights

**An 83.62 GB quantized checkpoint generated `2` on a Linux CPU VM without
saving a model weight file to disk.** It took **4 min 30 s** to get that token.
This is a feasibility test, not a chat benchmark or a replacement for SSD
streaming.

The launcher staged 4.53 GB of fixed weights in RAM. As the model selected
experts, it fetched the needed byte ranges over HTTP and kept a bounded
180 MB expert cache. It also fetched 64 rows of the per-layer embedding
table as needed. The server supplied weight bytes; the VM did the inference.

| Recorded run | Result |
| --- | --- |
| Model / quantization | Qwen3.8 Flash-Next 177B / IQ3_S |
| Prompt / generated text | `1+1=` → `2` (one token) |
| Estimated peak memory | **5.34 GB** (4.98 GiB) |
| Time from launch to first visible token | **269.701 s** |
| HTTP response bodies received | **7.40 GB**, including initial header reads |
| Hardware / context | Linux x86-64 CPU VM, four inference threads, 256 tokens |
| Weight file on disk / swap | Neither |

The VM had **9.7 GiB of host RAM**. The run's 6 GB guard monitored an estimate
of the RAM backing the sparse `memfd` files plus process RSS outside those
mappings, sampled about every 25 ms. It was not a test on a physical 6 GB
machine or under a kernel-enforced cap. Logs were saved to disk; the model
weights were not. A single token establishes neither sustained throughput
nor response quality.

[Terminal replay (MP4, 12×, reconstructed from the logs)](evidence/terminal-replay.mp4)
· [Timed events](evidence/events.jsonl)
· [Backend log](evidence/backend.log)
· [Generated output](evidence/stdout.txt)

## Reproduce

Use a disposable Linux x86-64 environment with no active swap, Bash, a C compiler,
Python 3.10+, sufficient available RAM for the guard and the OS, and network
access to Hugging Face. The launcher refuses to run with active swap.
Expect several gigabytes of web traffic and several minutes for the run.

Download and extract the **Ubuntu x64 CPU** build of
[llama.cpp b13046 (commit `90cbf22e9`)](https://github.com/ggml-org/llama.cpp/releases/tag/b13046).
Keep `llama-completion` and its companion shared libraries from the same
archive together. The hook relies on that shared-library build's symbols.

From the repository root:

```sh
cd experiments/qwen3.8-flash-next
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt

cc -O2 -Wall -shared -fPIC -Iheaders \
  flash177/qwen_expert_pager.c -ldl -o flashpager.so

set -o pipefail
# Replace this with the path to the extracted binary.
LLAMA_COMPLETION=/path/to/llama-completion
python flash177/run_flash.py \
  --backend "$LLAMA_COMPLETION" --hook ./flashpager.so \
  --output run-6gb --cache-mb 180 --workers 24 --chunk-mib 8 \
  --prompt '1+1=' --tokens 1 | tee run-6gb.events.jsonl
```

Run from this directory with a fresh output directory. Check that the
summary reports output `2`, exit code 0, no errors, and all 48 routed
layers. The source is the [ISTA-DASLab IQ3_S GGUF at the pinned revision](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/ed59f92082b1e93c0e96d60a8b11aab089b52f09/IQ3_S).
The repository contains no model weights.

## Chat-speed follow-up

[Budget replay and an experimental PLE-only transport](CHAT-SPEED.md) investigate
a different setup: the whole core stays local and only the lookup table is
read over the network. This is **not** a faster result for the
6 GB expert-streaming setup above.
