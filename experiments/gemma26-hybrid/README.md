# Gemma 4 26B Q4: exact expert paging (experimental)

**Linux x86-64, Python 3.12+, CPU only.** This is separate from the
stable `gemma-26b-q4` installer. It does not modify the published GGUF,
change its routing decisions, install a kernel driver, or require sudo.
The downloader/runtime stay pinned to the same Q4_0 revision and llama.cpp
b13046 as the local recipe. A C compiler (`cc`) is needed for the hook.
The first run can install the pinned CPU binary automatically.

```sh
python3 iw.py recipe gemma-26b-q4-hybrid --plan
python3 iw.py recipe gemma-26b-q4-hybrid \
  --dir /path/on/ssd/gemma26-hybrid --cache-gib 7 --tokens 8 --prompt '1+1='
```

`--plan` reads and verifies the first 16 MiB only. Use a filesystem with
sparse files and hole punching (the command tests this). The default has
a 7 GiB persistent range-cache cap, not a requirement to download that
much before it runs. Reserve about **9 GiB free** for this choice, including
the working file and headroom (the exact budget is printed). An explicit
`--ram-staging --cache-gib 0` puts the working file in a sparse memfd
instead of SSD; it is not the default and needs enough available RAM.
Existing `.partial` files from the full-model installer are not reused.

## Prefetch 75%, stream the rest

```sh
python3 iw.py recipe gemma-26b-q4-hybrid --local-75 \
  --ram-staging --ram-mib 512 --tokens 4 --prompt '1+1='
```

This prefetches roughly 10.96 GB of the pinned 14.62 GB checkpoint: all
fixed weights, then complete expert pairs spread evenly across layers up to
the 75% byte cap. This is a deterministic starting placement, not a
measured expert popularity ranking. The missing quarter is only requested
when actually routed and does not join the persistent SSD cache. It may
temporarily exist in the RAM cache and working mapping. 25% describes the
checkpoint partition, not the number of bytes transferred during a prompt.

With `--ram-staging`, the working mapping is in RAM; the persistent
75% remains on SSD. Leave at least 12 GB of SSD space including runtime
headroom. Without `--ram-staging`, allow at least 14 GB for the sparse
working copy as well. Use `--dir /path/on/ssd` to choose the destination.
Repeat the same command to reuse the cached ranges, or add `--preload-only`
to populate them without inference. Keep `--local-75` in subsequent runs.
This hybrid is **CPU only**. The synthetic native fixture checks exact Q4
parity and web misses. [Recorded full-model runs](RESULTS-2026-12-13.md)
produced four tokens on a Ryzen 5 5500 with roughly 75% of the checkpoint
cached on SSD. First text took 279.3 s after preparation with a 512 MiB RAM
cache, and generation fetched 1.30 GB over HTTPS. Full-model parity against
local inference and controlled WAN speed comparisons remain unverified.

## What the modes do

- First stage **1,771,779,104 bytes** outside MoE expert matrices, including
  the verified tensor metadata, in a sparse working GGUF. The nonresident
  expert payload is not downloaded up front. Sparse-file length is the
  checkpoint's logical size, not actual disk use.
- When the native router picks experts, the controller gets the IDs.
  Reads use bounded RAM, then integrity-checked SSD ranges, then exact
  HTTPS ranges on the immutable revision. Unselected experts aren't fetched.
  The native hook refuses to run an expert operation without the right route
  and a supply acknowledgement. It only supports directly mapped CPU
  weights with the pinned GGML scheduler ABI; GPU and multi-slot use are
  deliberately not enabled.
- `--mode sync` reads each operation's weights on demand. In `--mode overlap`
  the known down-projection ranges are queued separately while the
  gate/up projection can execute as soon as its own weights are available.
  This overlaps **operations within the same routed layer**. It does not
  run subsets of experts within one fused matmul or predict routes.
  Retired expert interiors are hole-punched after native synchronization;
  overlapping boundary pages are retained until teardown.
- Partial-range integrity comes from the pinned HTTPS origin, strict
  Range validation and a verified checkpoint header; the cache records
  digests to detect local corruption. This does not independently prove
  every range against the whole-file SHA-256. The full local installer
  remains the option for whole-checkpoint SHA-256 verification.

Use the same pinned Q4, prompt, batch, context and CPU settings for timing
`sync` versus `overlap`. Use separate cold caches or run both warm with
verified comparable cache state. JSON on stderr reports staging time,
first visible text after backend launch, origin bytes, cache hits and time
waiting for expert operations. The backend’s first-text figure excludes initial fixed staging. The CLI
releases its buffered text only after validating the native operation receipts; include it when comparing cold starts. These are not
production chat-speed claims. On a completely cold cache, eight experts in
each of 30 layers represent roughly 803 MB of routed weights per position,
so overlap alone cannot promise chat speed over the internet. Range IDs also
reveal which weights are in use; the prompt text is not sent to the host.
Output parity against a full model should
be checked separately with the same engine and decode flags.

## Verification

```sh
cd experiments/gemma26-hybrid
python3 -m unittest -v test_gemma_hybrid_layout test_pager
python3 test_native_pager.py --backend-dir /path/to/llama-b13046
```

The native fixture uses real pinned GGML Q4_0 computation with a synthetic
weight fixture, a real local cache and a loopback HTTP origin. Both modes
produce the same 1,024 output bytes as a complete local mapping while only
eight missing expert ranges are served over HTTP. A refused read never
gets an acknowledgement. This fixture is not full Gemma inference, not
a physical WAN comparison, and not proof of speed gains.
