# Flash-Next at chat speed: stream the table, not the experts

**Status: an exact row transport and runnable prototype, not a chat-speed result.**
The original 6 GB/no-weight-files-on-disk experiment is unchanged by default.
This alternative keeps the first shard on the inference machine. It needs
more memory, and the documented configuration keeps that first shard on disk.
The remote machine provides table bytes, not inference.

Start with the [paired hardware run](#test-the-prototype). For the evidence
behind that run:
- [Original IQ3_S and 6 GB/no disk](#fresh-iq3_s-baseline-three-actual-tokens):
  three actual tokens, about 318 s to the first and 83–85 s between tokens.
- [Exact, offline expert-cache oracle](evidence/iq3-s-expert-cache-oracle.json):
  still under 0.7 tok/s by link bandwidth alone on two observed positions at
  1 Gbit/s, even with unlimited demand-only retention. Not a general bound
  on other architectures or proactive prefetch.
- [Q2_0 local core and remote PLE](evidence/ple-native-parity.json):
  1,440 B of row payload per uncached position and 30,720 bit-exact native
  gather values; no end-to-end Qwen speed measurement.
- [Proposed RAM/VRAM placement](#which-hardware-is-plausible):
  try 36 CPU MoE layers on a 32 GiB RAM / 16 GiB VRAM machine, then measure.
  Keep the same quant and decode settings in both arms.

## What the old path must move

The pinned IQ3_S GGUF's three expert tensors per layer sum to **982.272 MB
per one-position decode** across 48 layers and top-10 routing. With a 180 MB
expert cache, at least **802.272 MB of the active weights** are missing even
if every resident byte belongs to the current route. At 1 Gbit/s, 5 tok/s
leaves 25 MB/token before latency, compute, or protocol overhead. A direct
pager needs at least **32.1 Gbit/s** for this optimistic one-position bound.
It would need at least **33 accepted positions per verifier pass** for a
speculative batch to close that gap on 1 Gbit/s even if every position reused
the exact same experts. These are conditional lower bounds, not an
impossibility proof for every inference algorithm or storage scheme.

Using the committed original trace, four prefill positions in most layers and
one in the last layer reached 1,359 unique layer/expert pairs. Their payload
is **2.765 GB**, vs **2.849 GB** in HTTP bodies for experts (adjacent range
over-fetch). This is prefill, **not** measured sustained decode. Even with
the fixed shard already loaded and perfectly chosen cache contents, this
particular prefill needs at least **20.7 s** on 1 Gbit/s with a 180 MB cache.
The actual cold first token was 269.701 s. The staged 4.525 GB fixed bytes
alone need at least 36.2 s on that link. Keeping a model process warm and
using a new prompt is not the same as measuring cold boot.

Reproduce from committed artifacts without downloading weights:

```sh
cd experiments/qwen3.8-flash-next
python3 flash177/decode_budget.py --gbps 1 --cache-mb 180 --rtt-ms 20
```

### Fresh IQ3_S baseline: three actual tokens

On the CPU cloud VM (Linux, four inference threads, no swap and 6 GB
sampled memory guard), a new prompt `1,2,3,` produced `4,5` in three visible
chunks. The first arrived at **317.871 s** after launch; the two following
gaps were **82.807 s** and **85.136 s**. Peak estimated
memory was **5.352 GB**. This was the
original expert-and-PLE CDN path, with no weight files on disk. Both
single-position decode passes used 480 layer/expert pairs; the byte-LRU
replay found **zero hits** in both. The passes pulled **989.594 MB** and **992.102 MB** of HTTP
expert payload (982.272 MB useful). The two intervals are **not** a
sustained benchmark. They show the limit is still there past the first token.

[Timed events](evidence/iq3-s-three-tokens.jsonl)
· [Native router log](evidence/iq3-s-three-tokens-backend.log)
· [Budget replay of this trace](evidence/iq3-s-three-tokens-budget.json).

Moving just the expert math to a server would shrink byte volume, but not the
48 data-dependent barriers if attention and routing stay local: even 20 ms
RTT would cost 960 ms per output position before any math. Moving contiguous
layers with their state to a remote inference server is a separate design.

## The pivot

The **28.800 GB PLE table is a lookup-only second shard**, identical across
the pinned Q2_0 and IQ3_S variants. Qwen's text path derives up to 16 row IDs
per position from tokens and recent token history before running the graph.
Each row is 90 bytes. Retain the local core, including all experts. Send
only the missing row IDs in **one request per prefetch batch**. For one
text position before cache hits, this is up to 64 bytes of IDs and 1,440
bytes of weights, plus HTTP overhead. No approximation in the row path.
Model numerics still depend on the selected quant and inference backend.

**Measured on the transport, not the model:** 16 real rows:
1,440 bytes returned in one POST, byte-for-byte equal to the pinned public
shard. Over 60 warm posts to a sample-only loopback server, median 0.441 ms,
p95 0.534 ms. The server had those sampled rows already; these numbers are
not WAN latency, random reads from a full remote SSD, or inference speed.
The stock launcher's earlier PLE request(s) were direct CDN ranges.
Simply putting a proxy in front of the same 16 range GETs will not solve
their delay. See [transport evidence](evidence/ple-row-transport.json).

A host serving actual traffic should keep the verified table locally,
ideally warm. Do not expose it publicly. The client does not send a raw
prompt, but row IDs are deterministic functions of the prompt and generated
tokens. Treat them as sensitive; use a server you trust, an SSH tunnel, or
an authenticated HTTPS reverse proxy. The server does not log the IDs.
Integrity depends on the trusted server verifying the complete source SHA-256
and keeping that file immutable while it serves. TLS protects the transit,
not against the table operator. The client checks the table identity,
header SHA-256 and body length; the trusted server returns rows in request order.

### Which hardware is plausible?

- **IQ3_S exact original variant:** 54.818 GB core. That already exceeds
  32 GiB + 16 GiB of nominal memory even before workspace, KV cache, and OS.
  Additional memory or an SSD-backed core with paging could work functionally,
  but paging bandwidth/latency may still miss the chat target.
- **Q2_0 (different quant of the same model):** 37.624 GB core. Candidate
  for 32 GiB RAM + 16 GiB VRAM, not for 6 GB. A header audit counted
  1,223 tensors (37,612,715,520 bytes) using pinned ggml quant row sizes.
  With `--gpu-layers all --cpu-moe-layers 36`, the expected assignment is
  23.98 GiB host and 11.04 GiB CUDA, leaving nominal headroom of 8.02 and
  4.96 GiB respectively before runtime allocations. With 34 CPU expert
  layers, the respective tensor sizes are 22.67/12.36 GiB and the active
  CPU expert payload drops from 498 to 470 MB per position. Start with 36
  for GPU headroom, then compare 34 once the actual allocation is measured.
  At 5 tok/s the CPU expert payload alone is about 2.49 GB/s in the first
  plan. That's compressed selected weight size, not measured DRAM traffic.

  These estimates follow the pinned [CPU-expert override](https://github.com/ggml-org/llama.cpp/blob/b13046/common/common.h#L1296-L1318)
  and [single-GPU layer placement](https://github.com/ggml-org/llama.cpp/blob/b13046/src/llama-model.cpp#L1958-L1984).
  The [CUDA source](https://github.com/ggml-org/llama.cpp/blob/b13046/ggml/src/ggml-cuda/ggml-cuda.cu#L4246-L4320)
  lists Q2_0 for matrix multiply including routed experts, but this does
  not establish which kernel will be used on a particular GPU. Packed
  buffers, GPU copies in host page cache, fallback ops, KV/recurrent
  state, context, the PLE window, work buffers and OS usage are not in
  these totals. The Q2_0 core must still be stored locally. No GPU run
  or speed is implied. See [all audited placements](evidence/q2-placement-audit.json);
  `python3 flash177/audit_q2_placement.py --libggml-base /path/to/libggml-base.so`
  reproduces the header audit with two verified 8 MiB range requests.
- **Time budget:** a blocking row fetch and local compute must total
  no more than 200 ms per output token. A baseline at 8 tok/s leaves about
  75 ms for the remote operation; at 6 tok/s, about 33 ms. Report p95 as
  well as the average. Cold start and warm-process TTFT are separate.

## Why a better expert cache alone is not enough on the observed IQ3_S run

An [offline cache oracle](evidence/iq3-s-expert-cache-oracle.json) had
perfect knowledge of every layer request in the recorded prompt and two
generated positions. It optimizes which exact experts to retain across
consecutive demands without prefetch. The full demand union and all
retained inactive experts have to fit at each layer event.

- **180 MB expert cache:** oracle mean 827 MB of new expert payload per
  decode position, compared with 982 MB for LRU. On 1 Gbps the oracle
  trace averages no more than 0.15 tok/s before other costs.
- **1,474 MB expert cache:** nearly all the room left in 6 GB after fixed
  weight bytes, with nothing practical reserved for the process. The
  oracle averages 181 MB per position, 0.69 tok/s even on a link giving
  its full nominal bandwidth. LRU uses 636 MB per position.
- **Infinite demand-only cache:** 224 MB and 137 MB still appear for the
  first time in these two positions, not during the prompt or earlier
  decode. Both exceed the 25 MB/token budget at 5 tok/s and 1 Gbps.

This is an exact optimization of a **short observed trace**, not a result
for every prompt and not a proof against prefetch or another architecture.
No model or network was rerun. The test excludes PLE, HTTP and compute;
numbers are selected compressed bytes rather than responses on the wire.
Reproduce with SciPy 1.17 using `python3 flash177/expert_cache_oracle.py`.

## Diagnose mmap page residency on the target host

After the first full-model run, capture the Q2_0 host expert page cache
before and after the measured prompts (or after checksum verification if
you want to see how much of that initial warmth survives). The diagnostic
uses Linux [mincore](https://man7.org/linux/man-pages/man2/mincore.2.html)
before reading the pinned header and reports separate embedding, CPU
expert and GPU-intended **file-cache** groups. It does not warm tensor
pages to measure them or clear system caches. The header read afterward
can touch the initial 16 MiB. Run it as the owner of the local core;
it refuses sparse/underallocated production input and does not hash all
weights. The paired gate still performs full checksum validation.

```sh
python3 flash177/q2_residency.py --core /path/to/Q2_0-00001-of-00002.gguf \
  --libggml-base /path/to/libggml-base.so --cpu-moe-layers 36
```

This is a snapshot, not a prediction of the next route or a VRAM reading.
Low CPU expert residency is a reason to measure page faults and storage
during inference; high file residency doesn't guarantee adequate bandwidth
or GPU placement. A [sparse tmpfs fixture](evidence/q2-residency-fixture.json)
with authentic header offsets confirmed exact deltas of 2 embedding, 7
expert and 3 GPU-intended pages; the same fake file was rejected by the
production input gate. No desktop or storage speed was measured.

## CPU expert kernel timing, not model speed

A pinned b13046 CPU microbenchmark used native `MUL_MAT_ID` for Q2_0
gate/up/down with 512 experts, 10 selected, width 2,560 and hidden width
640. It ran 36 sequential expert graphs per sample using four rotating
physical tensor banks (2.83 GB of generated weights), with changing
deterministic routes. Results were finite, repeatable for the same IDs,
and changed when routing changed. Same expert data gave the same output
in different slots.

| CPU threads | Median per 36 calls | p95 per 36 calls |
|---:|---:|---:|
| 1 | 61.48 ms | 62.33 ms |
| 2 | 43.01 ms | 45.06 ms |
| 4 | 21.16 ms | 22.27 ms |
| 8 | 12.76 ms | 15.93 ms |

Measurements are 24 samples per setting on one Zen 4 cloud VM, not a
desktop benchmark. The four banks are reused, which changes cache locality
relative to 36 distinct MoE layers. No routing, other model layers, GPU
synchronization, PLE requests, decoding, or TTFT are timed.
[Raw measurements](evidence/q2-cpu-expert-kernel.json).

```sh
L=/absolute/path/to/llama-b13046
mkdir -p .tmp
cc -O2 -Iheaders flash177/bench_q2_cpu_experts.c -L"$L" -lggml -lggml-base -o .tmp/bench-q2
LD_LIBRARY_PATH="$L" .tmp/bench-q2 "$L"
```

## RTT headroom: measured transport, not inference

Replayed batches of 16 and 64 authentic PLE rows over one reused localhost
connection, injecting a fixed delay once per POST. Each group checked all 25 warm
replies byte-for-byte, including reordered requests. The decode-sized batch
left the following budget for everything else, using the measured transport p95:

| Added delay | Observed decode POST p95 | Time left of 200 ms | Local throughput needed |
|---:|---:|---:|---:|
| 0 ms | 0.71 ms | 199.29 ms | 5.02 tok/s |
| 20 ms | 21.12 ms | 178.88 ms | 5.59 tok/s |
| 50 ms | 52.26 ms | 147.74 ms | 6.77 tok/s |
| 80 ms | 81.54 ms | 118.46 ms | 8.44 tok/s |

This calculation assumes a blocking miss on every position. It is design
headroom, not measured effective throughput or a latency guarantee: the delay
is synthetic, no WAN/TLS/remote disk was timed, and no model was generating.
A short batched prefill RPC used 64 rows; this does not measure TTFT for a chat
prompt, which can take multiple graph microbatches.

```sh
python3 flash177/bench_ple_rtt.py
```

[Raw transport measurements](evidence/ple-rtt-budget.json).

## Prompt prefill: the number of requests matters

In a loopback replay, 512 generated prompt positions requested 16 rows
each. The same 8,192 rows were installed and checked byte for byte under
every policy. The HTTP connection was warm but the client row cache was
empty. Using the protocol ceiling of 4,096 rows per POST, increasing
microbatch size from 32 to 256 positions cut 16 serialized POSTs to 2
with no extra traffic (737,280 response-body bytes) or backing pages.

| Fixed delay per POST | 32 positions | 128 positions | 256 positions |
|---:|---:|---:|---:|
| 50 ms | 876 ms | 251 ms | 142 ms |
| 100 ms | 1,678 ms | 460 ms | 247 ms |

Five trials per cell, median HTTP-plus-install time. These are generated
rows, not measured prompt TTFT; the replay does not run tokenizer, model,
GPU, or disk work. Bigger batches can increase runtime buffers, change
kernel behavior and change exact greedy outputs between different settings.
Try `--prefill-ubatch 128` first in the paired gate: it sets the same
batching on both arms. Default stays at 32. Requests with a short prompt
that already fits in one batch do not gain from this change. The input
knob was exercised in a local LFM smoke at 256; Qwen prefill must still
be measured. See [replay data](evidence/ple-prefill-batches.json).

```sh
python3 flash177/bench_ple_prefill_batches.py
```

## Candidate: plan known prompt rows before invoking the graph

A [planner](flash177/ple_prompt_plan.py) reads the actual Q2_0
PLE metadata and uses the pinned native tokenizer in vocabulary-only
mode. It computes the 2-/3-gram row identities for one fresh text
sequence, with explicit predecessor and EOS handling. On five
[sample prompts](evidence/ple-planner-prompts.txt), splitting at 1, 7,
32 or 128 positions produced identical ordered IDs. The three shorter
prompts had 240–304 distinct rows; a repetitive 456-token prompt had
440 rows (one theoretical POST rather than up to 15 graph batches).
A more varied 312-token prompt required 4,952 rows (two theoretical
POSTs, 445,680 response bytes). Dedup savings depend on the prompt.

The [results](evidence/ple-prompt-plans.json) are tokenizer/header
measurements. The planner does not warm the cache or alter generation
yet; IDs have not been cross-checked against a live Qwen graph. For a
future integration, use matching tokenization and KV history and keep
the actual graph's request as the source of truth. If the prediction
misses or disagrees, fetch the exact demanded row before gathering.

## The table server also needs warm storage

The PLE reply can be small while the table reader still touches many
disk pages. A [guest-cache experiment](evidence/ple-cold-storage.json)
used a 64 MiB disposable file on cloud ext4 virtual storage, verified
warm/cold page residency with mincore, and checked every returned byte.
It evicted only the fixture's own cache via per-file advice.

| Sample rows | Reply payload | Median guest cold storage read | Median warm serial gather | Median cold serial gather | Median cold 4-worker gather |
|---:|---:|---:|---:|---:|---:|
| 16 | 1,440 B | 65,536 B | 0.008 ms | 1.42 ms | 0.82 ms |
| 512 | 46,080 B | 2,107,392 B | 0.26 ms | 59.92 ms | 22.27 ms |

At 512 cold rows, p95 was 544 ms serial and 461 ms with four workers
(24 trials per case), while parallel reads made warm gathers slower. These
are only this VM's gather timings, not full-shard, SSD, WAN or chat results.
Don't turn on parallel reads by default based on this fixture. Back the
server with the local, verified table and measure cache state and cold
tails before drawing conclusions about TTFT. Serving one row via one
upstream range request is a different architecture.

```sh
python3 flash177/bench_ple_cold_storage.py --work-dir /path/to/owned/disk-scratch
```

## Test the prototype

Check `cat /proc/swaps` before downloading: Linux swap, including zram, is rejected. Use shared-library [llama.cpp b13046](https://github.com/ggml-org/llama.cpp/releases/tag/b13046)
matching your CPU/GPU backend, and the [pinned ISTA shards](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/ed59f92082b1e93c0e96d60a8b11aab089b52f09).
The full local-core/GPU run is **not verified** on the available CPU VM.
The GPU configuration below is a proposed starting point, not a claim it fits.

1. On your trusted table host, store the second shard. Start the row service
   on loopback. It verifies the full file before listening (one 28.8 GB
   sequential read, before benchmark time). Forward port 8766 to the
   inference machine through a private tunnel, e.g. SSH local forwarding.
   Set `IW_PLE_TOKEN` on both ends if adding bearer auth; do not pass secrets
   in command arguments. No server-side GPU required.

   ```sh
   python3 flash177/ple_rows.py --table /path/to/00002-of-00002.gguf --port 8766
   ```

2. On the inference host, store only the **first** shard. Verify the
   revision/hash, start the service, and wait for llama-server readiness
   before measuring warm-process latency.

   ```sh
   python3 -m pip install -r requirements.txt
   cc -O2 -Wall -shared -fPIC -Iheaders flash177/qwen_expert_pager.c -ldl -o flashpager.so
   mkdir -p .tmp
   python3 flash177/run_ple_only.py --backend /path/to/llama-server --hook ./flashpager.so \
     --core /path/to/Q2_0-00001-of-00002.gguf --quant Q2_0 --verify-core \
     --ple-row-url http://127.0.0.1:8766 --work-dir .tmp --context 2048 \
     --gpu-layers all --cpu-moe-layers 36
   ```

   The hook writes the verified header and requested PLE rows into a sparse
   RAM-backed mapping. No second shard is saved on the client. Physical
   allocation is page-granular, not 90 bytes per row. The sample cache has
   a cap and aborts instead of decoding over missing data. It does not evict
   rows by default; restart between larger runs as needed. The opt-in
   `--ple-evict` mode currently requires `--gpu-layers 0`. It punches only
   whole pages outside the incoming batch and preserves the GGUF header.
   A batch is not acknowledged if it cannot fit in the configured cap.
   To avoid invalidating an in-flight read, the native hook rejects a second
   prefetch until the [pinned scheduler's post-compute callback](https://github.com/ggml-org/llama.cpp/blob/b13046/ggml/src/ggml-backend.cpp#L2334-L2360)
   has confirmed the previous gather completed. If the backend changes, verify
   that contract again. The controller now evicts only the pages needed
   for the incoming batch, oldest first; it never drops a page that batch
   uses. CPU fixture results are not evidence for full-model or GPU execution.
   Log cold load separately; do not run in parallel with the baseline.

   On Linux with 4 KiB pages, `python3 flash177/test_ple_flow.py` confirmed
   64 native shared-mmap fixture gathers with byte-exact re-fetches across
   a page boundary, 63 page evictions, and a measured 8 KiB backing cap.
   It also confirmed that a prefetch issued before gather completion fails
   closed. See [fixture evidence](evidence/ple-page-window.json).

   A separate [pressure replay](evidence/ple-page-pressure.json) measured
   the previous bulk eviction versus incremental eviction at 8, 64 and
   192 MiB. At 192 MiB, the first pressured 16-row request took 155–167 ms
   with bulk eviction and 0.195–0.201 ms with incremental eviction
   (three paired seeds). Worst case across the three 300-batch trials
   was 166.94 ms versus 0.448 ms. Incremental eviction removed at most
   12 pages per batch versus 49,140, and increased typical pressure-batch
   cost by doing that work in smaller pieces. Both policies checked all
   rows byte-for-byte via shared mmap and respected the backing cap.
   Only controller installation was timed; these are generated rows,
   not a model run, and Python bookkeeping isn't included in the cap.

   Reproduce from the repository root:

   ```sh
   p=experiments/qwen3.8-flash-next
   mkdir -p .tmp
   git show d83cc5f6c1f90d01b03aa211037f5524a360675a:"$p/flash177/run_ple_only.py" > .tmp/bulk.py
   python3 "$p/flash177/bench_ple_page_pressure.py" --baseline-controller "$PWD/.tmp/bulk.py"
   ```

   A separate [native numerical parity test](evidence/ple-native-parity.json)
   fetched 28 real pinned IQ4_NL rows and ran the same CPU `GET_ROWS`
   operation against both the sparse HTTP-fed table and a compact local
   reference. Across 12 batches, 30,720 float32 values matched bit for bit,
   including reordered/duplicate indices and cross-page re-fetch after
   eviction. The backing stayed at or below 80 KiB; 89 pages were evicted.
   Skipping prefetch failed closed (exit 86) before output. This verifies
   actual GGML gather parity, not same-quant full-model token parity.

   ```sh
   mkdir -p .tmp
   python3 flash177/test_ple_native_parity.py --backend-dir /path/to/llama-b13046 --work-dir .tmp
   ```

3. Run the paired gate on a machine with both pinned shards available
   for the local reference. It verifies their full SHA-256 before launching
   two **sequential** servers on different loopback ports. Both use the
   same backend, context, placement, greedy sampler and a separate warm-up
   prompt. The second uses only the first shard locally; the verified PLE
   host supplies lookup rows. Every timed prompt must have its own evidence
   of nonempty remote row traffic. Warm-up, inter-request or cache-only
   batches cannot satisfy this gate.
   The launcher measures process load-to-healthy separately after checksum
   verification (not cold OS cache), and keeps both backend logs.

   ```sh
   python3 flash177/paired_chat_gate.py --backend /path/to/llama-server \
     --hook ./flashpager.so --core /path/to/Q2_0-00001-of-00002.gguf \
     --ple-local /path/to/Q2_0-00002-of-00002.gguf --quant Q2_0 \
     --ple-row-url http://127.0.0.1:8766 --work-dir .tmp \
     --gpu-layers all --cpu-moe-layers 36 > .tmp/paired-report.json
   ```

   The raw completion gate uses at least three new distinct prompts.
   No prompt-cache hits or truncated output are allowed. Greedy token-ID
   and text hashes must match and both runs must return at least 32
   streamed IDs **after** first visible text. Every remote trial must
   achieve ≤2 s visible first text and ≥5 tok/s over those 32 tokens.
   It does not count SSE events or aggregate final token IDs as new tokens.
   Use `--prompts` for an application-specific prompt suite; this is not
   a browser/UI benchmark. A different quant is not a parity control.

   The [local smoke report](evidence/paired-local-smoke.json) ran two
   independent LFM3 1.7B processes to validate the harness, not Qwen or
   remote PLE. Both generated 40 tokens for each prompt and matched exact
   hashes; `--smoke-model` can never report full-Qwen success. A separate
   negative check rejects receipts covering only a subset of prompts, altered token or text hashes, short/cached or
   truncated streams, missing remote payload, and missed speed targets.

Transport, native preload fixture and benchmark gate checks:

```sh
python3 flash177/test_ple_flow.py
python3 flash177/test_paired_gate.py
python3 flash177/bench_ple_row_transport.py  # real sampled CDN rows, not the whole checkpoint
```

Sources: [pinned Q2_0 allocation](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/blob/ed59f92082b1e93c0e96d60a8b11aab089b52f09/tensor-allocation/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.rco-allocation.txt)
· [pinned PLE graph and lookup](https://github.com/ggml-org/llama.cpp/blob/b13046/src/models/qwen4exp.cpp#L1315-L1445)
· [Engram lookup prior art](https://arxiv.org/abs/2601.07372).

### A cheap decode predictor does not remove the network tail

[Replay evidence](evidence/ple-decode-predictions.json): on 454 positions of
held-out authored English/Python text with the pinned Qwen tokenizer and table
geometry, an eight-candidate n-gram predictor covered the exact row set 20.3%
of the time. It sent an extra 11,520 response bytes per position before fallback,
compared with the unspeculated 1,440 bytes. Even with perfect overlap, modeled
p95 wait stayed at the full 50 ms RTT. A 16-candidate cap covered 21.4%.

The replay verifies exact fallback gathers with synthetic row values; it does
not measure model continuations, live HTTP, or a trained draft model. Keep
speculation out of the production path until a candidate can demonstrate useful
coverage and end-to-end overlap on real decode.

For the first hardware run, optionally add `--sample-resources` to the paired
gate. It samples Linux PSS, RSS, disk I/O counters and major faults for the
private subprocess group, including the row client and engine, separately for
startup/warm-up and measured prompts. It does not measure CUDA memory, unmapped
OS cache, or an absolute peak. Missing phases/counters mean insufficient samples,
not zero usage. Use a clean run without sampling to qualify the latency target.
[Local CPU instrumentation smoke](evidence/paired-resource-smoke.json) used a
small LFM model; it is not evidence of Qwen memory or performance.
