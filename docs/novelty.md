# Novelty check: what this project can claim

Dec 31, 2026 · AI-assisted literature check, independently checked the same day and corrected from `notes/plan-validation.md`

**Verdict:** the core claim survives only in a narrower form. No work found makes all of these choices in one online decision, but quantized CPU offload, and choosing compression level and tier together, are both already published. The lossless offload-vs-recompute flip across GPUs was measured on two GPUs and simulated on six (Stony Brook report), so a measured map with precision in the action space is still open.

## The claim, as narrowed

> One online decision, per block (per contiguous run for recompute) and covering running requests, that chooses among in-place quantization (int8/int4), CPU offload in FP16 *or* int4, and recompute priced explicitly, under one cost model with an accuracy term; and a measured map of how that choice shifts across GPU classes once precision is in the action space.

That this combination is open is an inference from the papers below, not something a source states. A reviewer could call it an AdaptCache extension, so cite AdaptCache first and use an AdaptCache-style utility as a baseline.

| Piece | Status | Closest work and how this differs |
| --- | --- | --- |
| 1. int4 CPU offload chosen beside in-place quantization and recompute, in one decision | **Open, narrowed** | AdaptCache and EvicPress choose compression and tier together from one quality-and-delay utility, without in-place GPU quantization or recompute as a costed action. Downshift already holds INT4 pages in host memory, but precision is inherited from earlier demotion, not chosen. TTKV and YAKV keep quantized KV in CPU memory by a static rule. |
| 2. Cross-GPU decision-flip map with precision | **Open, narrowed** | The Stony Brook report (FSL-26-02, Aug 2026) measured the lossless reload-vs-recompute flip on two GPUs (H200, RTX A5000); the six-GPU, 1,764-configuration comparison is a simulation. ReKV shows a precision-aware flip with link speed, and Pareto Atlas shows the accuracy-aware winner changing across L4, A100 and H100 for whole-engine settings. So "the best action depends on hardware" is not new. Stony Brook leaves quantization's effect on the crossover to future work, so this piece could be scooped. |
| 3. Accuracy term inside a multi-action cost model | **New only as this combination** | AdaptCache and EvicPress already have a quality term in their utility. TierKV assigns tiers under an accuracy budget. ReKV picks precision and recompute under quality gates. Downshift orders its ladder by an offline damage profile, and KVTuner picks per-layer precision offline. |
| Stretch: precision weighted by how many requests share a prefix | **Unclaimed** | MORI evicts shared prefix blocks last (eviction, not precision). Allotrope lets methods opt out of prefix sharing. Nothing links quantization to reference count. |

## Papers checked

"Read" is how each paper was covered in the first check or the validation.

| Work | What it chooses among | Piece 1 | Piece 2 | Read |
| --- | --- | --- | --- | --- |
| **[AdaptCache](https://arxiv.org/abs/2509.00105)** (v2 Jan 2026) | Compression method (including KIVI), rate and DRAM/SSD placement per stored context, maximizing quality against load delay | **Closest.** Lacks in-place GPU quantization, recompute as a costed action, per-block choice | No | Validation |
| **[EvicPress](https://arxiv.org/abs/2512.14946)** (Dec 2025) | Compression and tier from one quality-and-delay utility, re-profiled online | **Closest.** Tests token dropping only; calls quantization an easy extension | No | Validation |
| [Not All Thoughts Need HBM](https://arxiv.org/abs/2605.09490) (May 2026) | Per token: GPU, CPU FP16, CPU 8-bit, delete | Partial: no cost model, no recompute | No | Validation |
| [TTKV](https://arxiv.org/abs/2604.19769) (2026) | Per block: older blocks always go to DRAM quantized | Partial: static rule, no choice | No | Validation |
| [HA-RAG](https://arxiv.org/abs/2510.20878) (Oct 2025) | Precision and tier per chunk, by hotness | Partial: no joint cost model, no recompute | No | Validation |
| [Pareto Atlas](https://arxiv.org/abs/2609.17863) (Sep 2026) | Whole-engine settings; the accuracy-aware winner changes across L4, A100 and H100 | No | Partial: no offload or recompute | Validation |
| [Downshift](https://arxiv.org/abs/2612.18060) (Dec 2026) | In-place INT8→INT4→K4V2 ladder. A host tier holds evicted prefix pages at their current precision, including INT4. Running requests are never spilled; recompute by preemption is the fallback | Partial: offload precision is inherited, not chosen | No | Full |
| [Allotrope](https://arxiv.org/abs/2612.14202) (Dec 2026) | Platform for 9 mixed-precision KV methods in vLLM/SGLang; one-way conversions | Anticipated: future work keeps a high-precision copy on the host (§9), and §8 notes that low-bit pages would shrink transfer volume when paired with offloading | No | Full |
| [TripleKV](https://arxiv.org/abs/2611.25112) (Nov 2026) | GPU / DRAM / SSD placement with tool-call prefetch; no quantization | No | No | Full |
| [MORI](https://arxiv.org/abs/2606.00866) (v2 Nov 2026) | Per program: GPU / CPU / drop-and-recompute; no quantization | No | No | Full |
| [Stint](https://arxiv.org/abs/2611.20106) (Nov 2026) | Offload snapshot if allocation succeeds, else recompute; H200, with A100 tables in an appendix | No | No | About 60% |
| [Penelope](https://arxiv.org/abs/2611.00391) (v1 Oct 30, 2026) | Keep / offload / recompute by LRU with head-first eviction; the cost model only motivates the policy. No quantization | No | No | Earlier round, corrected |
| [ElasticKV](https://arxiv.org/abs/2609.33536) (Sep 2026) | Demotes to 8 high bits on GPU + FP16 on CPU under pressure, and promotes back; no cost model | Partial, reverse | No | Most of full text |
| [EfficientAgent](https://arxiv.org/abs/2609.33762) (Sep 2026) | Offload vs recompute admission; the time ratio differs on 3090 / H20 / H800, but for whole workloads on 2–8 GPUs, not per block | No | One axis only | Earlier round |
| [TierKV](https://arxiv.org/abs/2609.21172) (Sep 2026) | Mobile: FP16 sink / low-rank / flash offload, under an accuracy budget; no recompute | No | No | Earlier round |
| Stony Brook, "Understanding and Optimizing KV-cache Management for Long-Context LLM Inference" (FSL-26-02, Aug 2026) | Per block: reload from DRAM/storage vs recompute, roofline cost model. Measured on two GPUs (H200, RTX A5000); the 1,764-configuration comparison across six is simulated. HotStorage '26 | No | **Partial: lossless two-action version** | Full |
| [KVServe](https://arxiv.org/abs/2605.13734) (May 2026) | Per request: compression profile for disaggregated transfer; best profile switches with bandwidth | No | Partial: network bandwidth, compression only | Full |
| [TokenFlow](https://arxiv.org/abs/2510.02758) (EuroSys '26) | Per request: offload vs recompute, online min(t_IO, t_recompute); 4090 / A6000 / H200 | No | No (never shows the flip) | Full |
| [CacheOPT](https://arxiv.org/abs/2503.13773) (2025) | Per request: swap vs recompute by offline threshold; A100 only | No | No | Full |
| [ReKV](https://arxiv.org/abs/2611.08770) (Nov 2026) | Jointly picks BF16/Q8/Q4 and how many layers to recompute, under quality gates, for network handoff | Partial: no CPU tier, no in-place quantization, per layer cut | Partial: the best action changes with length and link; the L40S side is partly modelled | Validation |
| [Survey 2607.08057](https://arxiv.org/abs/2607.08057) (Jul 2026) | Survey. Its appendix (p. 26) describes a "compress-then-offload" transition: keep → compressed on GPU → compressed on CPU | States the idea behind piece 1 | No | Validation |
| [ARKV](https://arxiv.org/abs/2603.08727), [SpeCache](https://arxiv.org/abs/2503.16163), CacheGen, [Unified AI Gateway](https://arxiv.org/abs/2609.06940), InferCept, TensorRT-LLM NVFP4 host tier | Subsets of the actions, network transfer, or analytical only | No | No | Earlier round |
| KVTuner (ICML 2025), Kitty (MLSys 2026), MorphServe (MLSys 2026) | Offline per-layer precision; 2-bit format; weight quantization | No | No | Via citations or abstract |

## What changes in the plan

- **Headline:** lead with the one-decision claim and the measured, precision-aware map, not "offload vs recompute flips across GPUs".
- **Baselines:** vLLM recompute, vLLM offload, a quantize-only ladder and an AdaptCache-style utility. Reproduce the Stony Brook crossing on our GPUs as the lossless special case of the map.
- **Possible base:** Allotrope (on vLLM/SGLang) could supply the in-place quantization actions in the stage 4 port instead of writing them from scratch.
- **Stretch worth promoting:** prefix-aware precision is unclaimed and cheap once prefix caching exists (stage 1). Decide after the stage 3 results.
- **Speed matters:** Downshift and Allotrope both appeared in Dec 2026, and Allotrope names offload as future work. Post early and put out an arXiv preprint.

## Checked in the validation, and what is left

| Item | Answer |
| --- | --- |
| MonoKV | [2612.31925](https://arxiv.org/pdf/2612.31925): host KV pool for Ascend; no quantization found. Not a threat |
| MosaicKV | [2607.00760](https://arxiv.org/pdf/2607.00760): sparsity with an uncompressed CPU buffer. Not a threat. A second MosaicKV (SoCC '26) was seen as an abstract only |
| 2610.28637 | [KVLearn](https://arxiv.org/pdf/2610.28637): learned retention; joint compression is its future work |
| 2604.08426 | [YAKV](https://arxiv.org/pdf/2604.08426): static 4-bit KV in CPU memory. The technique itself is not new |
| SGLang HiCache | No quantize-on-offload for attention KV; int8 for Mamba state only, by startup flag ([source](https://github.com/sgl-project/sglang/tree/bece3a1a30cae399ff75e75e6177989adf44bfd8/python/sglang/srt/mem_cache/pool_host)) |
| LMCache | Lossy `fp8` and `turboquant` formats for second-level storage, set statically; CPU memory holds raw KV ([source](https://github.com/LMCache/LMCache/tree/ce3cbb09cd90d328358a16e581b0dbcf22453c2d/docs/source/mp)) |
| **FlexKV: still open** | [IEEE, Aug 2026](https://doi.org/10.1109/ICACTE71042.2026.11809488): switches between normal, quantized and offload modes. Only the abstract was readable. Get the full text through Cornell before claiming piece 1 |

**Not searched in the validation:** Google Scholar, OpenReview, and a pass through the 2026 conference programs.
