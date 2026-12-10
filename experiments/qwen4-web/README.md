# Qwen4-35B-A3B: stream experts from the web

This is the mode used in the recording. It fetches weights over HTTP and runs
inference locally. It's a proof of concept, not a replacement for SSD streaming.

## Run on Linux

You'll need Python 3 with `curses`, Git, CMake, C and C++ compilers, and
libcurl development headers (7.85 or later). Use a test environment with
swap already disabled and more free RAM than the estimated process peak.
The launcher refuses to run when swap is active.

From the repository root:

```sh
cd experiments/qwen4-web
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt

git clone --filter=blob:none https://github.com/ggml-org/llama.cpp
git -C llama.cpp checkout --detach 758aae5ae0839f5fffb3aafc3bfa3c1da98269b0
git -C llama.cpp apply --recount ../ple.patch
python apply_ple_retry.py llama.cpp/src/llama-ple-web.cpp
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_PLE_WEB=ON
cmake --build llama.cpp/build --target llama-completion -j4
cc -O2 -shared -fPIC -Illama.cpp/ggml/include qwen_expert_pager.c -ldl -o qwen_expert_pager.so

python iw.py --model qwen-sparse --source web \
  --prompt 'The capital of France is' --tokens 4 \
  --llama llama.cpp/build/bin/llama-completion --run-dir ./run-france \
  --threads 20 --range-gap-kib 768
```

Use a new output directory. Press **R** in the terminal UI to start.
`--threads 20` sets the HTTP worker count; inference used four CPU threads,
a 256-token context, and temperature zero. The optional 768 KiB setting
groups nearby ranges, trading extra bytes for fewer requests. It is off by default.

## Data from the recorded run

- [Run events](evidence/events.jsonl) and [model output](evidence/stdout.txt).
- **2 min 54 s** from pressing R to the first token; **3 min 50 s** until the
  terminal UI reported completion. The three steps after the first token took
  **18.5 s per token** on average. CLI timestamps start later, after the
  fixed-weight staging step.
- **5,724,315,648 bytes** estimated peak memory. This is a run estimate, not
  the total RAM required by the system.
- The main GGUF is **13.39 GB**. About **3.20 GB** was staged in RAM before
  inference. Expert reads transferred **1.27 GB** across **3,202** planned
  ranges, including bytes overread by grouping. On-demand reads of the
  separate BF16 n-gram table are not included. No weight file was written.
- Source weights: [ISTA-DASLab IQ2_S at a pinned revision](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/e16ce2d2a5dd6d30fbb0b65b53b98043a484ffce).
  This repository does not redistribute weights.

Throughput depends on the network and the weight host. This four-token run
does not measure answer quality or sustained chat performance.
