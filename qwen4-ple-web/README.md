# Qwen4: remote n-gram table, local inference

This separate llama.cpp patch keeps the main GGUF local and retrieves
only ranges of the BF16 n-gram table. It does not write remote weights
to disk, require a custom server, change Qwen4 hashing, or replace the
Gemma runtime. Passing a local file to `--ple` still works as before.
For remote **expert weights**, see the [separate IQ2_S demo](../experiments/qwen4-web/README.md).

## Build and run

Requires Git, CMake, a C++17 compiler, and libcurl development headers
7.85 or later. Set `iw` to your checkout of internet-weight;
`bash build_llama.sh` automates the build from the repository root.

```sh
iw=/path/to/internet-weight
git clone https://github.com/ggml-org/llama.cpp.git llama-ple-web
cd llama-ple-web
git checkout --detach 758aae5ae0839f5fffb3aafc3bfa3c1da98269b0
git apply "$iw/qwen4-ple-web/llama.cpp.patch"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_PLE_WEB=ON
cmake --build build --target llama-completion -j "$(nproc)"

table=https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/e16ce2d2a5dd6d30fbb0b65b53b98043a484ffce/ngram/Qwen4-35B-A3B-ngram-BF16.gguf
model=/path/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
build/bin/llama-completion -m "$model" --ple "$table" --no-warmup \
  -no-cnv -c 2048 -p 'Explain virtual memory in one sentence.' -n 20
```

If the local second shard contains only the PLE, this configuration
ignores it. Keep the numbered name of the first shard, and avoid
`-hf` in this test because it can fetch the shards into a persistent cache.
The tests used CPU. For GPU, build the matching backend and select your
usual offload flags. For full-model A/B, verify that the local table is
also BF16: some IQ4_XS releases include IQ4_NL instead. Match prompt,
seed, context and offload; test deterministic generation first with
`--temp 0`, from fresh processes.

## Verified

- Unpatched llama.cpp failed to open the reduced Qwen4 model without a
  local PLE, before making network requests.
- The patched graph matched **640 logits bit for bit** over 11 prompt
  tokens in two microbatches and four decode steps. CLI output matched.
- As controls, zeroing served rows changed the logits. Incorrect
  `Content-Range` and HTTP 200 instead of 206 failed before logits were emitted.
- On the real 40.96 GB table from ISTA-DASLab, 16 sparse rows matched curl
  byte for byte (4,096 useful bytes). A cold header and row test took
  9.72 s, including a RAM-cache repeat. This does not measure full-model chat.

## Reproduce the integration check

First build a vanilla baseline with tests:
`cmake -S . -B baseline -DLLAMA_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release`
and `cmake --build baseline --target test-llama-archs -j 4`.
Install NumPy and use the same toolchain for the patched build. The fixture
is upstream's synthetic model, with its PLE separated and converted to BF16.

```sh
src="$iw/qwen4-ple-web"
mkdir -p fixtures
baseline/bin/test-llama-archs -a '^qwen4exp$' -s 1 -o fixtures
baseline_lib="$PWD/baseline/bin"
web_lib="$PWD/build/bin"
c++ -std=c++17 -O2 -Iinclude -Isrc -Iggml/include "$src/decode.cpp" \
  -L"$baseline_lib" -Wl,-rpath,"$baseline_lib" -lllama -o decode-baseline
c++ -std=c++17 -O2 -DPLE_WEB_PROBE -Iinclude -Isrc -Iggml/include "$src/decode.cpp" \
  -L"$web_lib" -Wl,-rpath,"$web_lib" -lllama -o decode-web
PYTHONPATH=gguf-py python "$src/test_integration.py" fixtures/qwen4exp-moe.gguf \
  ./decode-web --baseline ./decode-baseline --completion build/bin/llama-completion --platform
python "$src/check_hf.py" ./decode-web
```

## Limits

Use a separate BF16 GGUF from a trusted, preferably revision-pinned source.
The reader deduplicates rows, groups adjacent ranges, and limits row-data
cache to 16 MiB per model; metadata and work buffers are additional.
It checks exact sizes, `Content-Range`, and ETag when present, but has no
independent manifest of range hashes. The host can see text-derived
offsets. Distant rows can still require multiple HTTP requests and the
graph waits for the rows to arrive.

## Optional relay

If you already host the table on another computer, start the optional
single-file relay there:

```sh
python3 qwen4-ple-web/relay.py /path/bf16-table.gguf
```

Use `--origin http://127.0.0.1:8765/table` for a local check. For remote
access, use a private HTTPS proxy and pass its URL with `--origin` in the
TUI or `--ple` in llama.cpp. Do not expose the Python server directly.
Hugging Face remains the default. The relay batches up to 32 ranges.
The integration fixture made **7 requests for 47 distinct ranges** and
matched the same 640 logits. That does not guarantee lower latency.
