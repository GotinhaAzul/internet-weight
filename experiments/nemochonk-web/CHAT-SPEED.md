# Narrowing the NemoChonk Nano decode bottleneck

The CPU VM can generate text from web-supplied weights without persisting
them. That does not make the WAN pager a chat runtime. The decode target here
is **five newly generated tokens per second after the first visible text**.
The five-position prompt optimization is separate.

## What was tested

On the same VM, compare identical Nano UD-IQ2_XXS model, greedy sampling,
`Once upon a time` prompt, four CPU threads, eight HTTP workers, batch size
five for prefill, 256 MiB of expert cache, and nine requested outputs.
With ordinary global LRU, the rotating layers evict each other before
their next visit. Retention balances bytes across layers, evicting the
coldest recent experts from the layer using the most RAM. Previously
fetched experts get a recency-weighted score. It never fetches a prediction
or changes the model's top-10 routes; a miss still blocks for exact weights.

The launcher stages the fixed tensors once in an anonymous, sealed-size
Linux memfd. LRU and layer retention run in independent child processes.
Both start without any expert pages, KV state or HTTP connection reuse.
Between arms it punches complete routed bank extents and verifies physical
memfd allocation matches the fixed-only value. Partial page punches of
individual experts can leave allocated zero pages, so just emptying the
logical LRU is not a sufficient reset. Neither arm writes a GGUF or uses
swap. The service supplying byte ranges does not receive raw prompt text.

## Reproduce

Use the pinned CPU executable, headers and pager from [the base experiment](README.md).
Run this with no other memory-heavy tasks on the VM. This is a multi-gigabyte,
multi-minute paired test, not an interactive preset.

```sh
E=experiments/nemochonk-web
set -o pipefail
python "$E/run.py" --backend "$L/llama-completion" --hook .tmp/nemochonk-web/pager.so \
  --output .tmp/nemochonk-web/decode-ab --source ud-iq2 \
  --prefill-batch 5 --cache-mib 256 --ram-mib 4096 --max-http-mib 14200 \
  --workers 8 --threads 4 --prompt 'Once upon a time' --tokens 9 --compare-policies \
  | tee .tmp/nemochonk-web/decode-ab.events.jsonl
python "$E/analyze_decode.py" .tmp/nemochonk-web/decode-ab.events.jsonl
```

The order is LRU then layer retention. A shared staging cost is measured once,
not counted twice. The comparison checks all observed route sets and complete
stdout; it rejects either arm with fewer than eight native decode steps.
WAN conditions and server-side cache can differ between arms. Counts and exact
bytes are more stable evidence than a single elapsed-time ratio.

## Result on this VM

| Same 256 MiB expert budget | Global LRU | Layer retention |
| --- | ---: | ---: |
| Native decode evaluations after the first token | 8 | 8 |
| Native decode time | 188.764 s | 132.386 s |
| Decode throughput | **0.0424 tok/s** | **0.0604 tok/s** |
| Time per decode step | 23.60 s | 16.55 s |
| HTTP body per decode step | 455.15 MB | 317.56 MB |
| Accepted range GETs per decode step | 550.25 | 385.75 |
| Cache hits | 0 | 679 |
| First visible text after starting backend | 76.98 s | 70.97 s |
| Fixed staging + case time to first text (derived) | 146.55 s | 140.53 s |
| Sampled peak physical memory accounting | 3.83 GiB | 3.84 GiB |

All 252 route sets and the complete output matched. The fixed staging was
69.56 s and 3.488 GB of HTTP bodies, shared once by the arms. Both had the same
1.531 GB of prompt expert bytes and no prompt cache hits. The different
first-text times are **not** evidence that decode retention sped up prefill.
The retention policy saved 30.2% of decode response bodies and the eight-step
rate was 42.6% higher in this ordered pair. This is a single short
continuation, not a repeatable WAN speed ratio or a chat-speed result.

[Run receipt and audit](evidence/ud-iq2-decode-ab.receipt.json) ·
[Exact route trace](evidence/ud-iq2-decode-ab.events.jsonl) ·
[LRU backend](evidence/ud-iq2-decode-ab.lru.backend.log) ·
[Layer-retention backend](evidence/ud-iq2-decode-ab.layer-retain.backend.log).



## Why shortcut routing is not enough by itself

The [pinned NemoChonk graph](https://github.com/ggml-org/llama.cpp/blob/765f2807b246849c2691b83e175b4401c0e055f7/src/models/nemochonk.cpp)
uses an early per-layer residual to route the **current** positions. It enables
implementations to overlap that layer's weight copy with its mixer. It does
not tell a local process the next output token or the required experts in
all later layers at once. This implementation remains blocking. Published
[CUDA cache/prefetch work](https://github.com/V3sr/chonk.cpp) uses fast host
memory and PCIe, not random access over a public WAN. Its tok/s does not
predict performance here.

A 1 Gbit/s link with no overhead can supply 25 MB per token at five tok/s.
Ten experts in all 28 layers of this checkpoint contribute about 455 MB per
single-position decode. Even a perfectly chosen 256 MiB cache would leave
more than 186 MB of those weights absent at the start of every position.
This bound counts payload only and applies to a demand pager without prior
prediction. The analysis script also calculates the minimum bytes with
unlimited retention of everything **already requested**, using the actual
IDs from the trace, not a hypothetical model-wide hit rate.

A credible next configuration keeps weights off the WAN during decode,
for example expert pages in RAM (hot experts in VRAM) or a local NVMe tier.
That changes residency, memory requirements, and possibly privacy/storage
trade-offs. Verify cold load, warm-process first text, and sustained decode
on the chosen device before calling it chat speed. A long-term benchmark
would require several distinct prompts and at least 32 post-first-text
tokens per prompt; the test here is deliberately smaller.


### The bottleneck after retention

Across eight steps, the controller took 130.616637 s inside the retained
arm's 132.385750 s of native decode (98.66%). That interval includes HTTP,
writes, eviction and controller overhead; it is not pure network time.
Subtracting it leaves **1.769113 s total, 221.139 ms per step**; the LRU
residual was 1.978068 s total, 247.259 ms per step. This is diagnostic
subtraction, not a resident CPU benchmark. Removing WAN waits can change
native scheduling, access patterns and timing.

All 28 routed layers still experienced a miss in every decode step. Even if
we reduced every layer to one serial round trip, 5 tok/s would allow only
7.14 ms per barrier *before* payload and compute. The same CDN returned 416
for two disjoint ranges in a single GET. Separate, exact 64-byte GETs took a
median 129.79 ms over seven samples with the HTTP/2 connection warm. That is
a request service time, not an ICMP/TCP RTT measurement; it illustrates that
one tiny blocking GET per layer would still be slow on this endpoint.
[Probe receipt](evidence/ud-iq2-cdn-transport.receipt.json) ·
`python experiments/nemochonk-web/probe_transport.py` reruns the bounded probe.

With unlimited retention of all previously requested experts, the eight
observed decode positions still introduce an average **125.90 MB/token** of
first-ever expert bytes. On a perfectly efficient 1 Gbit/s link they cap
this demand-driven trajectory at **0.99 tok/s** before serial waits or compute.
At 5 tok/s they would need 5.04 Gbit/s even in that ideal cache; the actual
bounded policy's 317.56 MB/token would need 12.70 Gbit/s. These are conditional
limits for the measured trajectory and link, not universal limits on model
inference or prefetch.

The full ultralow-quant checkpoint is about 24.92 GiB before runtime buffers.
The 9.7 GiB host cannot keep it fully resident. The smallest credible
constraint change is to keep experts local before chat: stage this same
checkpoint into RAM/VRAM once on a host with enough memory (still no GGUF file
on disk), or explicitly permit an SSD-backed tier. Those are distinct
configurations. Neither this experiment nor the transport probe measures
either one's token throughput.
