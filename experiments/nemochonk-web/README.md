# NemoChonk Nano from web-streamed weights

Experimental Linux x86-64 CPU-only run. A pinned Hugging Face checkpoint supplies
**bytes**, not inference. All fixed model tensors and cache misses come from exact
HTTPS ranges. The local llama.cpp process generates tokens from a sparse,
anonymous Linux `memfd`; no regular GGUF or swap file stores model weights.
The temporary `ram-only.gguf` is a symlink to an inherited anonymous descriptor,
removed on exit. Logs and normal program files may be on disk.

This is not the Shortcut MoE overlap implementation, a chat preset, or a
memory limit enforced by the kernel. The current router callback blocks until all
required byte ranges are resident. It does not speculate, overlap HTTP with the
mixer, or run MTP. Runs are single-slot, text-only, and limited to short prompts.
The host serving weights receives requested byte ranges, not a raw prompt.
Request patterns may still expose information; use only non-sensitive prompts
with a third-party host. A pinned revision and exact response ranges are
checked, not a complete file hash (the file is not downloaded in full).

## Reproduce

Run from the repository root. Use an already extracted [llama.cpp b13554
Ubuntu x64 CPU release](https://github.com/ggml-org/llama.cpp/releases/tag/b13554)
(commit `765f2807b246849c2691b83e175b4401c0e055f7`). Keep the executable with
its companion libraries. Archive SHA-256:
`f1a183b3c3505ecf929e5a4c2f9c399d5a4901064a0efd833dc6e44798548fb0`.
The matching `ggml/include` headers (`ggml.h`, `ggml-backend.h`,
`ggml-alloc.h`) are required; do not substitute older headers or a different
binary. Python needs `httpx[http2,socks]` (SOCKS support is optional without a SOCKS proxy).
The VM must have swap disabled and enough available RAM to fit the fixed tensors
plus controller, cache, and a safety margin.

```sh
mkdir -p .tmp/nemochonk-web
L=/absolute/path/to/extracted/llama-b13554
H=/absolute/path/to/pinned/llama.cpp/ggml/include
cc -shared -fPIC -O2 -Wall -Wextra -Werror -I"$H" \
  experiments/nemochonk-web/pager.c -ldl -o .tmp/nemochonk-web/pager.so
python -m unittest discover -s experiments/nemochonk-web -p 'test_*.py' -v
python experiments/nemochonk-web/run.py --backend "$L/llama-completion" --plan
python experiments/nemochonk-web/run.py --backend "$L/llama-completion" \
  --hook .tmp/nemochonk-web/pager.so --output .tmp/nemochonk-web/run \
  --source ud-iq2 --cache-mib 64 --prompt '1+1=' --tokens 3 --expect '^\s*2'
```

`--plan` only reads the GGUF header and reports requirements. The default
UD-IQ2_XXS has about 3.46 GB of fixed data and 455 MB of active routed expert
data per uncached position. The other pinned sources can be planned separately;
a higher-precision variant may exceed the VM's RAM guard. The reported HTTP
count totals accepted response bodies, including header reads, and excludes
protocol overhead and failed responses. The approximate memory accounting
combines allocated memfd pages and process anonymous/file RSS; no swap is
required. Cache capacity concerns selected expert bytes, not a total RAM cap.

## Recorded VM run

Unsloth UD-IQ2_XXS (26.76 GB), four CPU threads, 64 MiB expert cache, greedy
decode and three output tokens. From `1+1=`, the first visible output was
`2`; the rest was a blank line and the start of another expression (`1`).
The run is a functional check, not a clean numerical-answer, quality or
chat-speed benchmark.

| Metric | Result |
| --- | ---: |
| First visible text, from launcher start | ~193 s |
| Fixed-weight stage | 66.1 s |
| Subsequent decode, two measured steps | 22.75 s/step |
| HTTP weight response bodies, whole run | 6.67 GB |
| Expert bytes fetched per evaluated position | 455.15 MB |
| Routed layers and full routing passes | 28 × 7 |
| Hits / misses at 64 MiB | 0 / 1,960 |
| Sampled peak memory estimate | 3.91 GB (3.64 GiB) |
| Peak allocation in anonymous memfd | 3.54 GB (3.30 GiB) |
| Regular on-disk weights / swap | neither |

[Run receipt](evidence/ud-iq2-cpu-vm.receipt.json) ·
[Range and routing trace](evidence/ud-iq2-cpu-vm.events.jsonl) ·
[Backend timings](evidence/ud-iq2-cpu-vm.backend.log) ·
[Generated text](evidence/ud-iq2-cpu-vm.output.txt).
