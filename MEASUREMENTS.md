# BF16 paging measurements

These experiments used the pinned official Gemma 4 E4B checkpoint on a cloud
VM with Python 3.12, PyTorch 2.11.0+cpu, and Transformers 5.5.0. The work
started at commit `92a3eaa`. The [recipe](EXPERIMENT.md) documents the
recommended settings. [Machine-readable frontier data](benchmarks/bf16-frontier.json)
covers the later runs; the full original bench notes remain in Git history.

**Result:** The retained profile produced `Do` (token **6294**) in **221.27 s**
in the A/B/A session, versus **1,031.90 s** at the initial baseline.
The path is dominated by HTTP waits on this source. Neither saturation of the
physical link nor full official-checkpoint parity against a desktop reference
was established. The reduced HTTP fixture matched three Transformers tokens
and covered failure cases. Ratings below describe the runs, not chat speed.

## Early HTTP range tests

Eight embedding intervals in the same order for each configuration.
Throughput is useful bytes divided by wall time. Some trials overlapped
and CDN warming was uncontrolled.

| MiB per range | Workers | Useful MiB | Time (s) | MiB/s |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 32 | 120.50 | 0.27 |
| 4 | 4 | 32 | 38.83 | 0.82 |
| 4 | 8 | 32 | 11.20 | 2.86 |
| 16 | 1 | 128 | 112.91 | 1.13 |
| 16 | 4 | 128 | 61.88 | 2.07 |
| 16 | 8 | 128 | 11.38 | 11.25 |
| 40 | 8 | 320 | 15.93 | 20.09 |
| 40 | 4 | 320 | 30.57 | 10.47 |
| 40 | 8 | 320 | 29.56 | 10.82 |

The 281,048-byte header took 20.49 and 26.16 s. The 4 MiB / eight-worker
trial accumulated 86.46 s waiting for responses and only 2.13 s reading
bodies. Worker times overlap and can include intermediary pauses.
Serial/parallel/parallel/serial fetches of four auxiliary metadata files
took 47.45 / 11.61 / 31.30 / 47.02 s.

## First six decoder blocks

BF16 CPU, four compute threads and eight HTTP workers. Samples omit
startup, embeddings and final projection, and overlapped a full run.

| Depth | HTTP bytes | Time (s) | Wait (s) | Compute (s) | Peak RSS (bytes) | Peak queued bytes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,143,108,620 | 107.90 | 107.76 | 0.104 | 958,627,840 | 212,364,290 |
| 4 | 1,143,108,620 | 69.47 | 69.33 | 0.104 | 1,269,100,544 | 584,662,022 |

At depth four, moving from 64 to 128 MiB pages took the same bytes in
46.23 s (46.09 s waiting, 0.099 s compute), with a 1,283,792,896-byte
RSS peak and 37 instead of 48 requests through block five. HTTP/2 reuse
was not adopted: four eight-worker trials (urllib, fresh HTTP/2, reused
HTTP/2, urllib) took 14.34, 12.10, 11.39 and 11.47 s.

Network-only replay of the exact six-block payload took **34.46 s**
across 12 requests at 128 MiB and **26.52 s** across seven at 192 MiB
(31.63 vs. 41.11 MiB/s). Inference with 192 MiB pages took 45.57 s
with the 640 MiB queue; a 1,152 MiB queue at depth six reduced that
sample to **24.17 s**, at **2,013,704,192 bytes** peak RSS. These trials
suggest scheduling headroom under a tighter queue, not a physical link limit.

## Official first-token runs

Same original Portuguese arithmetic prompt, same BF16 revision, eight
HTTP workers, four compute threads, one greedy token. Both initial
profiles fetched **9,289,456,172 bytes** and emitted ID **6294**.

| Configuration | TTFT (s) | End-to-end tok/s | Requests | Peak RSS (bytes) | Decoder wait (s) | Decoder compute (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 layer, 64 MiB | 1031.90 | 0.000969 | 227 | 1,175,408,640 | 736.78 | 0.708 |
| 4 layers, 128 MiB | 538.21 | 0.001858 | 161 | 1,373,102,080 | 321.38 | 1.507 |

The 128 MiB profile cut observed TTFT by **47.8%**. A third run with 192 MiB
decoder pages and 16,384-row output pages made **107** requests but took
**552.54 s** at **1,755,045,888 bytes** peak RSS. A fourth run raised the
queue to 1,152 MiB at depth six, retaining the same ranges. It took
**418.59 s**, at **2,073,870,336 bytes** peak RSS (1.93 GiB) and zero VRAM.

| Measured phase | Time (s) |
| --- | ---: |
| Header | 23.28 |
| Metadata and imports | 16.18 |
| Model construction | 0.10 |
| Embeddings including reads | 68.17 |
| Decoder page wait | 190.79 |
| Decoder compute | 1.68 |
| Output projection wait | 41.61 |
| Output projection compute | 1.03 |

These phases are partial; the model also spent time outside the timers.
Measured decoder throughput in that run was about 39 MiB/s, versus
41.11 MiB/s in the network replay. The whole-run useful rate was 21.16 MiB/s.

## Startup and embeddings

In A/B/B/A order, sequential header-then-metadata took 44.47 and 33.83 s;
overlap took 17.43 and 38.48 s. The mean fell from 39.15 to 27.95 s,
but one pair regressed. Embedding runs verified identical useful rows
by SHA-256 and retained the same total bytes for the measured prompt.

| Schedule | Wall time (s) | Requests | Bytes |
| --- | ---: | ---: | ---: |
| One table at a time | 70.86 / 67.21 | 22 | 292,864 |
| Shared queue | 48.74 / 56.55 | 22 | 292,864 |
| Shared queue with merged ranges | 48.49 / 38.06 | 18 | 292,864 |

Merged embedding ranges permit gaps up to 32 KiB, cap each span at 128 KiB,
and use at most eight workers in this profile. The combined official run
used overlapping startup and merged embeddings. It emitted **6294** in
**381.20 s**, transferred the same weight payload over **103** requests,
and peaked at **1,953,595,392 bytes** RSS (1.82 GiB).

| Measured phase | Time (s) |
| --- | ---: |
| Startup wall time | 21.80 |
| Tokenization and model construction | 0.16 |
| Embeddings including reads | 38.76 |
| Auxiliary weight wait | 53.24 |
| Decoder page wait | 213.21 |
| Output projection wait | 51.01 |
| Measured decoder, auxiliary, and projection compute | 2.65 |
| Other time to first token | 0.36 |

The embedding phase repeated 18 requests and 292,864 bytes. Controlled
fixtures confirmed that fewer requests did not change tokens.

## Auxiliary weights and output projection

Three contiguous auxiliary tensors total 55,055,872 bytes. All scheduling
variants matched their SHA-256 hashes. Each variant was replayed twice.

| Schedule | Requests | Wall time (s) |
| --- | ---: | ---: |
| Serial (previous path) | 3 | 64.25 / 59.89 |
| Three concurrent ranges | 3 | 19.35 / 15.27 |
| Merged adjacent ranges | 1 | 17.88 / 22.51 |

Prefetching the merged auxiliary range while reading embeddings reduced
official TTFT to **310.50 s** at **101** requests and **2,151,636,992 bytes**
peak RSS (2.00 GiB). Auxiliary wait fell from 53.24 s to roughly 14 μs.
The decoder and embedding times also changed despite fixed settings, so
the entire TTFT change cannot be attributed to prefetch.

The projection replay used sixteen 80 MiB ranges, eight concurrent
requests, and 1,342,177,280 bytes per run.

| Replay schedule | Time (s) | Payload throughput (MiB/s) |
| --- | ---: | ---: |
| Fixed windows | 53.23 / 51.95 | 24.05 / 24.64 |
| Replenish on completion in consumption order | 34.44 / 35.35 | 37.17 / 36.20 |

The official rolling projection took 36.07 s of wait and 1.12 s of compute.
The decoder queue had only about 62 MiB remaining at peak, less than one
projection page. Prefetching that output earlier therefore needs shared
budget accounting; the replay does not predict its speedup.

## A/B/A: early decoder and wider embedding reads

Fresh processes ran candidate, retained profile, then candidate again.
CDN warming was not controlled. The candidate (`76c60f8`) used
`--early-decoder --embedding-mode wide`. It cut embedding requests from
18 to 16 but overread **1,305,600 bytes**.

| Order / profile | TTFT (s) | ID | Bytes | Requests | Peak RSS (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1. Candidate | 209.56 | 6294 | 9,290,761,772 | 99 | 2.06 |
| 2. Retained | 221.27 | 6294 | 9,289,456,172 | 101 | 2.02 |
| 3. Candidate | 230.52 | 6294 | 9,290,761,772 | 99 | 2.05 |

The candidate's best time was 209.56 s but did not repeat; its mean was
220.04 s, only 1.23 s below the retained run. A disjoint two-range request
returned HTTP 416 and was not adopted. In the retained run, measured
decoder, auxiliary and projection compute totaled **1.96 s** of 221.27 s.
Decoder wait was 145.54 s and projection wait was 38.78 s.

## One header request on the pinned revision

One exact 206 replaces separate prefix and header requests, without
extra bytes. Custom origins keep the generic two-request path. The
fixture failed on the old request count and passed with identical token
IDs and checkpoint bytes on the new path. In A/B/B/A replay, the two-request
path took 12.11 / 10.27 s; one request took 6.21 / 5.67 s, with identical
header and metadata hashes.

The official run used **100 requests** for **9,289,456,172 bytes**, emitted
**6294** again, and peaked at **2.06 GiB**. The header took 7.95 s, but total
TTFT was **237.59 s**, compared with 221.27 s for the earlier profile.
Decoder wait rose to 171.87 s. The reproducible gain is one less dependent
startup request, not an end-to-end TTFT improvement.

## Replay commands

```sh
python bench_http.py --mib 16 --workers 1 4 8
python bench_http.py --mib 16 --workers 8 4 1
python bench_decoder_network.py
python bench_startup.py
python bench_aux_head.py auxiliary
python bench_aux_head.py head
python bench_aux_head.py head --reverse
```
