# Plan validation

Dec 31, 2026 · Independent check of `docs/spec.md` and `docs/novelty.md`, as asked in `notes/handoff-plan-validation.md`

**Overall verdict: proceed with changes.** No source found does either unclaimed piece in full, the models and tools exist as described, and memory pressure is easy to create on a 24 GB card. Three things need to change. First, the novelty claim is too wide: quantized CPU offload, and choosing compression level and tier together, are both already published. Second, the decision map needs a different axis. For a single block, link time alone favors reloading over recomputing on both a 4090 and an L4; a flip appears once each reload pays a fixed cost, and then as a different break-even *run length* on each GPU. That cost is unmeasured and decides the result, so measure it before building the policy. Third, stage 1 is under-budgeted (about 45–60 h, not 30–35) and its nano-vllm parity check won't work as written. Stage 0 can start as planned.

**How this was checked.** Labels: **Fact** = read in the linked source or run here; **Inference** = reasoning from facts; **Opinion** = judgement. I read the deciding passages of Downshift, Allotrope, EfficientAgent and the Stony Brook report in the PDFs. Three subagents checked the rest, and I re-checked their most consequential findings (marked †) in the source. Nothing was run on an NVIDIA GPU.

## Claims

Verdicts: confirmed, wrong, or unverifiable; "wrong in part" means the row mixes true and false. One row is an omission: something the docs should have said. Every row is a fact unless labelled.

### The four deciding papers

| Claim in the docs | Verdict | What the source says | Source |
| --- | --- | --- | --- |
| Downshift: online in-place INT8→INT4→K4V2 ladder, damage as KL to BF16, Dec 11 2026 | confirmed | v1 Dec 11, v2 Dec 20. Built on vLLM 0.26.1; RTX PRO 6000, H100, H200 | [2612.18060](https://arxiv.org/pdf/2612.18060) |
| Downshift: offload and recompute "only as fallbacks"; piece 1 "No" | **wrong** (incomplete) | §3.4 has a host tier for evicted prefix pages, copied "at its current precision", so INT4 pages do go to CPU. Running requests are never spilled, and precision follows from earlier demotion rather than a separate choice. Present in v1 too | [2612.18060](https://arxiv.org/pdf/2612.18060) p. 6 |
| Downshift: <1 ms demotion vs 98 ms (1K) to 2.8 s (32K) recompute, ~145 ms offload; 1% vs 27% SLO misses | confirmed | Same figures. Recompute beats offload at 1K and loses at 32K: a measured flip by *length* | [2612.18060](https://arxiv.org/pdf/2612.18060) |
| Allotrope: 9 policies in vLLM/SGLang, one-way conversions, offload named as future work | confirmed | H100 and RTX PRO 6000 | [2612.14202](https://arxiv.org/pdf/2612.14202) |
| Allotrope anticipates offload only in "the reverse direction" (high-precision copy on host) | **wrong** | §9 says that, but §8 also says low-bit pages "can further shrink PCIe, storage, and network transfer volume" when paired with offloading | [2612.14202](https://arxiv.org/pdf/2612.14202) p. 12 |
| EfficientAgent: offload/recompute ratio 0.91 (3090), 0.60 (H20), 1.08–1.87 (H800) | confirmed, but misread | These are whole-workload time ratios on 2–8 GPUs with 30B-class models, not per-block costs. 0.60 is a replay with a large enough host tier; the live H20 run was 1.01. Per token, H20 reload is over 6× cheaper than recompute | [2609.33762](https://arxiv.org/pdf/2609.33762) Tables 1, 8 |
| EfficientAgent: 98.1% of prompt tokens reusable | confirmed | Same | [2609.33762](https://arxiv.org/pdf/2609.33762) |
| Stony Brook: flip "already measured on six GPUs" | **wrong** | Measured on **two** (H200, RTX A5000) with a SATA SSD. Six GPUs and 1,764 configurations come from a closed-form simulator | [FSL-26-02](https://www.fsl.cs.stonybrook.edu/docs/llm/amir26kvcache-rpe.pdf) §3.3, §4 |
| Stony Brook: lossless two-action version; HotStorage '26 unconfirmed | confirmed | How quantization moves the crossover is "left to future work" (p. 27). The report embeds a paper with a HotStorage '26 header | [FSL-26-02](https://www.fsl.cs.stonybrook.edu/docs/llm/amir26kvcache-rpe.pdf) |

### Other papers

| Claim in the docs | Verdict | What the source says | Source |
| --- | --- | --- | --- |
| TripleKV: GPU/DRAM/SSD, prefetch, no quantization | confirmed | One H100 NVL | [2611.25112](https://arxiv.org/pdf/2611.25112) |
| MORI: per program GPU/CPU/drop; shared prefixes evicted last | confirmed | H200, B300 | [2606.00866](https://arxiv.org/pdf/2606.00866) |
| Stint: offload if allocation succeeds, else recompute | confirmed | §4.2 | [2611.20106](https://arxiv.org/pdf/2611.20106) |
| Stint: H200 only | **wrong** | Appendix I also has A100 tables and mentions H100 | [2611.20106](https://arxiv.org/pdf/2611.20106) |
| Penelope: keep/offload/recompute "with cost models", Nov 2026 | **wrong** in part | The policy is LRU with head-first eviction; the cost model only motivates it. v1 is Oct 30 | [2611.00391](https://arxiv.org/pdf/2611.00391) |
| ElasticKV "statically keeps" 8 bits on GPU | **wrong** † | Demotes under pressure and promotes back; reduced fidelity is "invoked on demand" | [2609.33536](https://arxiv.org/pdf/2609.33536) |
| Reversible precision is a differentiator | **wrong** † | ElasticKV's transitions are already reversible; Downshift can restore dropped bits from a host mirror | [2609.33536](https://arxiv.org/pdf/2609.33536) p. 5 |
| TierKV: mobile, FP16/low-rank/flash, no recompute | confirmed | It also assigns tiers under an accuracy budget, which weakens piece 3 | [2609.21172](https://arxiv.org/pdf/2609.21172) |
| KVServe: profile switches with bandwidth; compression only | confirmed | Also has accuracy buckets and four prefill GPU types | [2605.13734](https://arxiv.org/pdf/2605.13734) |
| TokenFlow: online min(t_IO, t_recompute); 4090/A6000/H200; EuroSys '26 | confirmed | §4.2.3 | [2510.02758](https://arxiv.org/pdf/2510.02758) |
| CacheOPT: offline length threshold, A100 only | confirmed | 4,000-token threshold | [2503.13773](https://arxiv.org/pdf/2503.13773) |
| ReKV: pieces 1 and 2 "No" | **wrong** (understated) † | Jointly picks BF16/Q8/Q4 and how many layers to recompute, under quality gates, and reports the best action changes with length and link. Network handoff, per layer cut | [2611.08770](https://arxiv.org/pdf/2611.08770) |
| ARKV, a subset of the actions | confirmed | Full precision / quantize / evict per token; no offload | [2603.08727](https://arxiv.org/pdf/2603.08727) |
| SpeCache, a subset | confirmed | Low-bit GPU copy, FP16 on CPU | [2503.16163](https://arxiv.org/pdf/2503.16163) |
| CacheGen, a subset (network) | confirmed | Online, per chunk: encoding level or recompute | [2310.07240](https://arxiv.org/pdf/2310.07240) |
| Unified AI Gateway, analytical only | confirmed | The rescope report's quotation "not an implemented online system" is not in the paper | [2609.06940](https://arxiv.org/pdf/2609.06940) |
| InferCept, a subset | confirmed | Preserve/swap/discard per request | [2402.01869](https://arxiv.org/pdf/2402.01869) |
| TensorRT-LLM NVFP4 host tier: fixed rule | confirmed | Only cold pages; expanded on return | [blog 30](https://nvidia.github.io/TensorRT-LLM/latest/blogs/tech_blog/blog30_KV_Cache_Compression_in_TensorRT-LLM.html) |
| AMD ROCm blog: 4-bit KV to DRAM, fixed split | confirmed | MI355X; the doc gave no URL | [ROCm blog](https://rocm.blogs.amd.com/software-tools-optimization/4bit-KV-LMcache/README.html) |
| KVTuner (ICML 2025): offline per-layer precision | confirmed | Same | [PMLR](https://proceedings.mlr.press/v267/li25dd.html) |
| Kitty (MLSys 2026): 2-bit format | confirmed | Uses Triton kernels, so also a stage 2 reference | [MLSys](https://mlsys.org/virtual/2026/oral/3746) |
| MorphServe (MLSys 2026): weight quantization | confirmed | Same | [MLSys](https://mlsys.org/virtual/2026/oral/3816) |
| Survey 2607.08057, C5 as motivation only | **wrong** in part † | Its appendix (p. 26) describes a "compress-then-offload" transition: keep → compressed on GPU → compressed on CPU. It states the idea behind piece 1 | [2607.08057](https://arxiv.org/pdf/2607.08057) |
| A survey names "speculative decoding × tiered KV" as unmeasured | **wrong** in part | It names speculative decoding × *distributed* KV as a design gap | [2607.02574](https://arxiv.org/pdf/2607.02574) |
| Venues: vLLM SOSP '23 | confirmed | Same | [2309.06180](https://arxiv.org/abs/2309.06180) |
| Venues: Orca OSDI '22 | confirmed | Same | [USENIX](https://www.usenix.org/conference/osdi22/presentation/yu) |
| Venues: Sarathi-Serve OSDI '24 | confirmed | Same | [USENIX](https://www.usenix.org/conference/osdi24/presentation/agrawal) |

### Models, vLLM, hardware, prices

| Claim in the docs | Verdict | What the source says | Source |
| --- | --- | --- | --- |
| Qwen3-1.7B: Apache-2.0, 28 layers, 8 KV heads, 32K | confirmed | Head dim 128, 16 query heads; card says 32,768, config allows 40,960 | [config](https://huggingface.co/Qwen/Qwen3-1.7B/raw/main/config.json), [card](https://huggingface.co/Qwen/Qwen3-1.7B/raw/main/README.md) |
| Qwen3-0.6B, same architecture | confirmed | Same layers, KV heads and head dim, so **identical KV size per token**. Hidden 1024, so head dim ≠ hidden/heads | [config](https://huggingface.co/Qwen/Qwen3-0.6B/raw/main/config.json) |
| `CachePolicy`, `SecondaryTierManager`, `OffloadingSpec` in v0.35.0, loaded by module path | confirmed | Marked experimental. LRU and ARC are the built-ins | [docs](https://docs.vllm.ai/en/v0.35.0/features/kv_offloading_usage/) |
| They cannot control in-place quantization | confirmed | KV dtype is engine-wide, with skipped layers the only exception. No hook found in source | [v0.35.0](https://github.com/vllm-project/vllm/tree/v0.35.0/vllm/v1/kv_offload) |
| They cannot control recompute | **wrong** † | A custom spec supplies the manager; a lookup miss ends the hit and the rest is recomputed. So it can choose a cut point (load the head, recompute the tail), not arbitrary blocks. The tail is the expensive part to recompute, so this is the less useful direction | [scheduler.py](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py) |
| Possibly an int4 host tier in the port | confirmed as possible (inference from the interfaces) | Needs a custom worker and buffers, and must expand to the engine's dtype on load | [v0.35.0](https://github.com/vllm-project/vllm/tree/v0.35.0/vllm/v1/kv_offload) |
| v0.35.0 as the version to pin | confirmed, but not latest | v0.36.0 came out Dec 25 and changed the offload base classes † | [releases](https://github.com/vllm-project/vllm/releases) |
| *(missing from the spec)* vLLM already has int4 and int8 KV kernels in Triton | **omission** † | `int4_per_token_head.py`, 1,200 lines, dequantizes inside paged attention. One dtype per engine, no per-block tag. It rotates K, V and the query (Hadamard) before packing, so its int4 format cannot simply be mixed with FP16 or int8 blocks in one attention call | [source](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/attention/ops/int4_per_token_head.py) |
| vLLM dropped V100 | confirmed | Needs compute capability 7.5 or higher | [install docs](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html) |
| T4 support unconfirmed | **wrong** | T4 is listed as supported, but slow. Avoiding Kaggle/Colab is still right | [install docs](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html) |
| About 21% of vLLM PRs merge | **wrong** † | PRs opened Dec 31 2025 – Dec 30 2026: 16,129 merged, 11,163 closed unmerged, 10,797 open. 42% of opened, 59% of decided. A first-timer's rate is likely lower and could not be measured | [GitHub search](https://github.com/vllm-project/vllm/pulls) (API counts) |
| About a month to close | **wrong** for merged PRs | Six sampled days: median 2.1 days for merged (n=308), 30 days for closed unmerged (n=238) | [GitHub search](https://github.com/vllm-project/vllm/pulls) (API counts) |
| Beginner issues available in `bench` / `[KV Offload]` | confirmed, named ones taken | #78474 and #78860 are open † but already have PRs. The "132 open" count is unverifiable: GitHub shows 14 `good first issue`, and the cited site returned 403 | [#78474](https://github.com/vllm-project/vllm/issues/78474), [#78860](https://github.com/vllm-project/vllm/issues/78860) |
| RTX 4090: Vast.ai $0.43 | confirmed | Median $0.44 (third-party tracker) | [aliteq](https://aliteq.com/vast-ai-pricing) |
| RTX 4090: Runpod $0.89 | confirmed | Secure tier; community $0.34 | [Runpod](https://www.runpod.io/pricing) |
| L4: $0.69–0.74 | confirmed | Runpod $0.69, Modal $0.74. Vast.ai median is $0.28 | [Runpod](https://www.runpod.io/pricing), [Modal](https://modal.com/pricing) |
| A100: Vast.ai $0.65 | confirmed for 40 GB only | 40 GB $0.54–0.69; 80 GB $0.88–1.12 | [aliteq](https://aliteq.com/vast-ai-pricing) |
| Modal: $30 free a month | confirmed | Needs a payment method on file | [billing docs](https://modal.com/docs/guide/billing) |
| Weka trace through AIPerf | confirmed, but unusable at 32K | Median request 88.8K tokens; 0 of 393 sessions fit whole. It holds hashes, not text, so it cannot test accuracy | [dataset](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126), [AIPerf](https://github.com/ai-dynamo/aiperf) |
| Triton trails state of the art | confirmed, narrowly | 2.1–2.7×, for forward passes on a B200 in BF16. Nothing on decode or Ada | [Tri Dao](https://tridao.me/blog/2026/flash4/) |
| nano-vllm as a parity baseline | confirmed, with limits | 1,385 lines counted †. Refuses greedy sampling †, needs KV blocks in multiples of 256 †, offline API only | [repo](https://github.com/GeeeekExplorer/nano-vllm) |
| `nvidia-smi -q` records PCIe generation and width | confirmed | Current values can drop when idle, so record under load | [docs](https://docs.nvidia.com/deploy/nvidia-smi/index.html) |

## Novelty

**Piece (a), int4 CPU offload chosen per block beside in-place quantization and recompute: not found in full, but the claim must narrow.** `docs/novelty.md` missed the closest prior work.

| Work | What it already does | What it lacks |
| --- | --- | --- |
| **[AdaptCache](https://arxiv.org/pdf/2509.00105)** † (v2 Jan 2026), missed | Picks compression method (including KIVI), rate and DRAM/SSD placement per stored context, maximizing quality against load delay | In-place GPU quantization, recompute as a costed action, per-block choice |
| **[EvicPress](https://arxiv.org/pdf/2512.14946)** † (Dec 2025), missed | Joint compression and tier choice from one quality-and-delay utility, re-profiled online | Tests token dropping only; calls quantization an easy extension |
| [ReKV](https://arxiv.org/pdf/2611.08770) † | Joint precision and recompute with quality gates | CPU tier, in-place, per-block |
| [Downshift](https://arxiv.org/pdf/2612.18060) | In-place quantization, INT4 pages in host memory, and recompute in one system | A choice between them; offload precision is inherited |
| [Not All Thoughts Need HBM](https://arxiv.org/pdf/2605.09490) † (May 2026), missed | Per token: GPU, CPU FP16, CPU 8-bit, delete | Cost model, recompute |
| [TTKV](https://arxiv.org/pdf/2604.19769) (2026), missed | Per block: older blocks always go to DRAM quantized | Any choice; static rule |
| [HA-RAG](https://arxiv.org/pdf/2510.20878) (Oct 2025), missed | Precision and tier per chunk, by hotness | Joint cost model, recompute |

What is still open (**inference** from the above) is all of these in one online decision: per block, covering running requests, with in-place quantization, FP16 *or* int4 offload, and recompute priced explicitly, under one cost model with an accuracy term. A reviewer could call it an AdaptCache extension, so cite AdaptCache first and use it as a baseline.

**Piece (b), the cross-GPU map with precision in the action space: not found, and stronger than the docs say in one respect.** The lossless flip was *measured* on only two GPUs, so a measured map on real hardware is itself still useful. But "the best action depends on hardware" is not new:

- ReKV shows a precision-aware flip with link speed (its L40S side is partly modelled).
- [Pareto Atlas](https://arxiv.org/pdf/2609.17863) † shows the accuracy-aware winner changing across L4, A100 and H100 for whole-engine settings, without offload or recompute.
- The Stony Brook report names quantization's effect on the crossover as future work, so this piece could be scooped.

**"Not yet checked" list, closed:**

| Item | Answer |
| --- | --- |
| MonoKV | [2612.31925](https://arxiv.org/pdf/2612.31925): host KV pool for Ascend; no quantization found. Not a threat |
| MosaicKV | [2607.00760](https://arxiv.org/pdf/2607.00760): sparsity with an uncompressed CPU buffer. Not a threat. A second MosaicKV (SoCC '26) was seen as an abstract only |
| 2610.28637 | [KVLearn](https://arxiv.org/pdf/2610.28637): learned retention; joint compression is its future work |
| 2604.08426 | [YAKV](https://arxiv.org/pdf/2604.08426): static 4-bit KV in CPU memory. The technique itself is not new |
| SGLang HiCache | No quantize-on-offload for attention KV; int8 for Mamba state only, by startup flag ([source](https://github.com/sgl-project/sglang/tree/bece3a1a30cae399ff75e75e6177989adf44bfd8/python/sglang/srt/mem_cache/pool_host)) |
| LMCache | Lossy `fp8` and `turboquant` formats for second-level storage, set statically; CPU memory holds raw KV ([source](https://github.com/LMCache/LMCache/tree/ce3cbb09cd90d328358a16e581b0dbcf22453c2d/docs/source/mp)) |

**How strong this search was.** About 28 arXiv queries, citation graphs for 13 papers and 6 extended web searches. Not covered: Google Scholar, OpenReview, and a pass through 2026 conference programs. **[FlexKV](https://doi.org/10.1109/ICACTE71042.2026.11809488)** (IEEE, Aug 2026) switches between normal, quantized and offload modes; only its abstract was readable. Get the full text through Cornell before claiming (a).

## Feasibility

The memory and timing numbers here come from `uv run python scripts/kv_budget.py`, which is arithmetic on published specs. Its main assumptions (40% of peak FLOPS for prefill, 80% of link rate, 90% of VRAM usable) are constants at the top of the file.

### Memory

| | FP16 | int8 | int4 |
| --- | --- | --- | --- |
| KV per token (both models) | 114,688 B | 59,136 B | 30,464 B |
| Per 16-token block | 1.835 MB | 0.946 MB | 0.487 MB |
| Tokens that fit in 24 GB, 0.6B | 177,787 | 344,800 | 669,318 |
| Tokens that fit in 24 GB, 1.7B | 158,177 | 306,768 | 595,491 |

The 4090 and L4 both have 24 GB, so they fit the same number. In FP16 with 0.6B, a card fills at about **5 requests of 32K, 21 of 8K, or 86 of 2K** tokens. Creating pressure is not a problem (**inference**); the spec's worry about small models is about the wrong quantity.

### Transfer vs recompute, one 16-token block

Microseconds. Recompute is a block's share of a large prefill batch.

| GPU, Qwen3-0.6B | Reload FP16 | Reload int4 | Recompute at position 0 | at 8K | at 32K | Recomputed alone, at least |
| --- | --- | --- | --- | --- | --- | --- |
| L4 | 73 | 19 | 581 | 1,822 | 5,543 | 2,936 |
| RTX 4090 | 73 | 19 | 213 | 668 | 2,033 | 874 |
| A100 80GB | 73 | 19 | 113 | 354 | 1,077 | 455 |
| H100 SXM | 36 | 10 | 36 | 112 | 340 | 263 |

### Is the flip plausible?

Yes, but as a break-even run length, and only if fixed costs are real. All **inference** from the script, to be tested by the stage 3 microbenchmarks.

**On link time alone, mostly no.** This is the share of peak FLOPS recompute needs to tie with a reload, for 0.6B at position 0, its best case. About 30–60% is plausible in practice.

| GPU | vs FP16 reload | vs int4 reload |
| --- | --- | --- |
| L4 | 319% | 1,202% |
| RTX 4090 | 117% | 441% |
| A100 80GB | 62% | 234% |
| H100 SXM | 39% | 147% |

- By 8K every figure is above 100%.
- These assume a host copy already exists. If the copy-out is also charged to the action, halve them: the 4090 then ties at about 58% against FP16, but int4 still needs 73% on an H100 and more elsewhere.
- The L4's FLOPS basis is ambiguous. Its page's higher figure would halve its row.

**With a fixed cost per reload, yes, on every pair.** This is the longest run from position 0, in tokens, that is faster to recompute than to reload:

| Fixed cost | L4 | RTX 4090 | A100 80GB | H100 SXM |
| --- | --- | --- | --- | --- |
| 5 ms, FP16 / int4 | 144 / 128 | 512 / 384 | 1,328 / 752 | 4,224 / 2,208 |
| 50 ms, FP16 / int4 | 1,312 / 1,216 | 3,392 / 2,896 | 6,128 / 4,848 | 13,216 / 10,624 |
| 145 ms, FP16 / int4 | 3,104 / 2,944 | 6,944 / 6,288 | 11,264 / 9,760 | 22,448 / 19,728 |

145 ms is Downshift's measured offload stall, from a larger model on a busy vLLM engine. Leo's engine could be far lower, so the right row is unknown until measured. Recompute has fixed costs too, which the script leaves out.

What follows:

1. **4090 + L4 can show a flip**, for runs between the two break-even lengths. An H100 widens that window a lot.
2. **int4 offload matters less as fixed cost grows.** At 145 ms it moves the 4090's break-even by under 10%. At 5 ms it moves the H100's by about half.
3. **Recompute cannot be a single-block action.** One pass reads all the weights, so an isolated block costs at least 874 µs on a 4090 against 73 µs of link time to reload. It also needs every earlier block present. The unit has to be a contiguous run.
4. **0.6B is the right model for early tokens.** Both models carry the same KV, but 1.7B costs 3.2× more to recompute at position 0, 1.7× at 8K and 1.2× at 32K. A bigger model moves away from the flip.
5. **Link speed is a useful controlled axis.** For 0.6B on a 4090, recompute wins on link time below 8.6 GB/s against FP16 and 2.3 GB/s against int4 at position 0; at 8K those drop to 2.7 and 0.7.

### Hours

The stage table sums to 125–155 hours and the timeline to 132–161, consistent with the stated 130–160. **Opinion:** the totals are optimistic.

- **Stage 0, 10–15 h:** realistic if the porting traps below are known in advance.
- **Stage 1, 30–35 h:** tight. nano-vllm is only 1,385 lines, but size understates scheduler debugging. The author of yalm [reported](https://news.ycombinator.com/item?id=42417857) about three full-time weeks, roughly 120 h, for one engine with its write-up. Expect 45–60 h.
- **Stage 2, 20–25 h:** realistic for int8 if built from vLLM's Triton kernels. Mixing int4 in per block is likely to overrun, because vLLM's int4 format uses a rotation the others don't.
- **Stage 3, 35–45 h:** the least realistic. It has five actions, about eight baselines (two or three reimplemented), an ILP oracle, accuracy runs and two GPUs. Expect 60–80 h, or cut baselines.

At 8–10 h a week, Jan 15 – May 21 gives about 145–180 h, against roughly 165–215 h on these estimates (all five stages plus 20 h of write-ups). The fixed cut order will probably be needed.

## Risks

**Does stage 0 parity work on MPS in fp32? Yes, with CPU as the reference.**

- **Fact (run here, torch 2.16.0, M3 Max):** at Qwen3-0.6B attention shapes, MPS fp32 matched CPU fp32 to 5e-7 (built-in attention) and 8e-7 (hand-written); fp16 was off by about 2e-3. This used random tensors, not the real model.
- **Fact:** the weights take about 2.4 GB in fp32, once the tied output head is counted once.
- **Fact:** PyTorch has an open report of wrong fp32 matmul on MPS ([#193487](https://github.com/pytorch/pytorch/issues/193487)). Run parity on CPU first, then MPS.
- **Fact:** `transformers` is not a project dependency yet, so the parity test needs it added.
- Porting traps: head dim is 128, not hidden/heads (1.7B hides this bug); q/k RMSNorm comes before RoPE; the embeddings are tied; the Hugging Face default is `do_sample: true`.

**Does Triton support int4 dequantization on Ada? Yes.**

- **Fact:** Triton v3.9.0 supports compute capability 8.0 and up ([repo](https://github.com/triton-lang/triton)); Ada is 8.9. It has no int4 type, so store uint8 and unpack with shift and mask, as vLLM's kernel does.
- **Fact:** there is [no macOS wheel](https://pypi.org/project/triton/), so kernel work needs a Linux GPU box from day one.

**What won't work as written:**

| Item | Problem |
| --- | --- |
| Second GPU "L4 or A100" | Usable, but both share the 4090's nominal PCIe Gen 4 link, so the map varies compute, not the link |
| Weka trace at 32K | Doesn't fit these models |
| nano-vllm parity | Block size 256 vs 16, no greedy mode, no latency metrics; needs matched settings and a custom harness |
| "Start from Triton's fused-attention tutorial" | Contiguous tensors and half backward pass; no paging |
| Reusing int4 blocks directly after reload | Works in Leo's engine only; the vLLM port must expand them |
| Static FP8 baseline on a 4090 | vLLM's FlashAttention path needs Hopper or newer; use its FlashInfer or Triton backend |
| int4 accuracy at these sizes | One paper saw 8-bit CPU KV cut GSM8K from 58% to 20% on a 7B reasoning model ([2605.09490](https://arxiv.org/pdf/2605.09490), n=50) †. Measure the damage table before building the policy |

## Proposed spec changes

For Leo to decide; nothing in `docs/` was edited. In order of importance:

1. **Put a go/no-go before stage 3.** Spend 3–5 hours on microbenchmarks first: the fixed cost and time of reload and recompute by run length, and int4 KL and GSM8K damage on 0.6B. They decide which rows of the tables above are real.
2. **Change the unit from "per block" to "per contiguous run of blocks"** for recompute, add a fixed cost per action and the copy-out to the cost model, and make run length the map's main axis. Consider splitting one run between reload and recompute, which the Stony Brook report argues for.
3. **Narrow the claim** to the one-decision wording under Novelty. Add AdaptCache and EvicPress as closest prior work, and AdaptCache's utility as a baseline. Drop "reversible precision".
4. **GPUs: 4090 + L4 as the base pair, plus an H100 as a third point.** Drop the A100: it sits between the others. At $2.69–4.39 an hour on [Runpod](https://www.runpod.io/pricing), 15 H100 hours cost about $40–66, inside the budget. Add link speed as a controlled axis.
5. **Correct "already measured on six GPUs"** to "measured on two, simulated on six".
6. **Stage 2:** start from vLLM's Triton int4/int8 kernels and use them as baselines. The new part is mixing precisions per block, so first decide on an int4 format without the rotation, or handle rotated and plain blocks separately. In-place int8→int4 demotion depends on the same choice.
7. **Stage 4:** say a custom `OffloadingSpec` can choose a load/recompute cut point, but only load-the-head, recompute-the-tail. Port offload placement first; recompute may rarely win there. Choose v0.35.0 or v0.36.0 when the port starts, not now.
8. **Benchmarks:** make synthetic multi-turn chat primary and drop the Weka trace at 32K.
9. **Upstream:** replace "21% merge, about a month" with 42% of opened and 59% of decided; pick a new issue in February.
10. **Hours:** raise stage 1 to 45–60 h, and define nano-vllm parity with matched block size and sampling. Raise stage 3, or cut it to four baselines: vLLM recompute, vLLM offload, a quantize-only ladder, and an AdaptCache-style utility.
11. **`docs/novelty.md`:** fix the Downshift, Allotrope, ElasticKV, Penelope, Stint, ReKV and survey rows, and replace "Not yet checked" with the table above plus FlexKV.
