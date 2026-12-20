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

## Faster prompt processing: exact expert union

Use this opt-in mode for a short prompt on the pinned UD-IQ2_XXS model:

```sh
python experiments/nemochonk-web/run.py --backend "$L/llama-completion" \
  --hook .tmp/nemochonk-web/pager.so --output .tmp/nemochonk-web/run-batch5 \
  --source ud-iq2 --prefill-batch 5 --cache-mib 96 --ram-mib 4096 \
  --max-http-mib 6250 --workers 8 --threads 4 --prompt '1+1=' --tokens 3 --expect '^\s*2'
```

Instead of reloading overlapping expert weights for each prompt position, the
native graph exposes up to five exact top-10 rows together. For each block the
pager fetches their **union** once; each position still uses its own ten experts.
This does not predict future tokens, approximate the router or batch the
autoregressive decode steps. One-position mode remains available (and is the
default). The launcher rejects an undersized cache **before** staging fixed
weights; the five-position worst case needs 92 MiB on this checkpoint. The RAM
and swap checks remain active. `--max-http-mib` caps scheduled successful range
body sizes; protocol traffic, redirects and partial failed retries are excluded.

| Same checkpoint, CPU VM, prompt and three-token output budget | Scalar (64 MiB) | Batch 5 (96 MiB) |
| --- | ---: | ---: |
| Fixed-weight stage, cold process | 66.13 s | 78.83 s |
| Prompt eval, five positions (backend) | 126.01 s | 61.38 s |
| First visible text from launcher start | ~192.92 s | ~140.71 s |
| HTTP expert bytes for the whole prompt | 2.276 GB | 1.637 GB |
| Successful range requests, complete run | 4,287 | 3,393 |
| HTTP body bytes, complete run | 6.674 GB | 6.034 GB |
| Expert bytes per subsequent decode position | 455.15 MB | 455.15 MB |
| Decode time per step (only two steps) | 22.75 s | 21.44 s |
| Sampled peak memory estimate | 3.64 GiB | 3.68 GiB |

The batched run fetched **639,172,608 fewer bytes** with the same output bytes.
All 28 block masks matched the scalar reference's union over the five prompt
positions; the 56 masks in the two decode steps also matched. Neither run had a
single cache hit across callbacks. The improvement in expert bytes came from
deduplicating *within* the prompt batch, not from a warm cache. The cold processes
ran at different times over the WAN. In particular, the small decode-time change
is not evidence of a decode optimization: its bytes did not change. This is one
prompt, not a quality or logit-equivalence benchmark.

[Batch-5 receipt and exact output](evidence/ud-iq2-cpu-vm-batch5.receipt.json)
· [Routing trace](evidence/ud-iq2-cpu-vm-batch5.events.jsonl)
· [Backend timings](evidence/ud-iq2-cpu-vm-batch5.backend.log).

Compare the per-block route sets offline; no weights are loaded:

```sh
E=experiments/nemochonk-web
python "$E/compare_trace.py" "$E/evidence/ud-iq2-cpu-vm.events.jsonl" \
  "$E/evidence/ud-iq2-cpu-vm-batch5.events.jsonl" --prompt-positions 5
```

Optional native callback fixture with the same pinned headers (no model/network):

```sh
cc -O2 -Wall -Wextra -Werror -I"$H" "$E/test_hook.c" -ldl -o .tmp/nemochonk-web/test-hook
.tmp/nemochonk-web/test-hook
# Each of these must refuse the fixture with exit code 86:
( .tmp/nemochonk-web/test-hook mismatch; test "$?" -eq 86 )
( .tmp/nemochonk-web/test-hook duplicate; test "$?" -eq 86 )
```

## Decode follow-up

See the [eight-step paired retention benchmark](CHAT-SPEED.md) for measured
decode tok/s, traffic, and limits to chat speed under the same no-file setup.
