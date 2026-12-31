# Novelty check: what this project can claim

Dec 31, 2026 · AI-assisted literature check, not yet independently verified (see `notes/handoff-plan-validation.md`)

**Verdict:** the project's core claim survives, but the cross-GPU map has to narrow. Of about 20 systems checked, none picks among in-place quantization, quantized CPU offload and recompute per block. The lossless offload-vs-recompute flip across GPUs, though, is already measured on six GPUs (a Stony Brook report). So the map is new only once precision and an accuracy cost are part of the action space.

## The claim, as narrowed

> An online, per-block policy that jointly chooses among keeping a KV block in FP16, quantizing it in place (int8/int4), offloading it to CPU in FP16 or int4, and recomputing it, under a shared GPU-memory, PCIe and compute budget with a calibrated accuracy cost; and a measured map of how that choice shifts across GPU classes once precision is in the action space.

| Piece | Status | Closest work and how this differs |
| --- | --- | --- |
| 1. int4 CPU offload as a per-block choice beside in-place quantization and recompute | **Unclaimed** | Allotrope's future work pairs precision changes with offload, but keeps the high-precision copy on the host, the reverse direction. ElasticKV statically keeps 8 high bits on GPU and FP16 on CPU, with no cost model. An AMD ROCm blog moves already-4-bit KV to DRAM on a fixed split, with no choice. |
| 2. Cross-GPU decision-flip map | **Narrowed** | The Stony Brook report (FSL-26-02, Aug 2026) shows reload-vs-recompute crossing on 6 GPUs, lossless only. KVServe shows the best compression profile switching with network bandwidth. New: the map over all five actions with an accuracy cost, e.g. where int4 offload beats FP16 offload because PCIe is the bottleneck (4090, L4). |
| 3. Accuracy term inside a multi-action cost model | **New as a combination** | Downshift uses a per-layer KL table to order its quantization ladder, and KVTuner picks per-layer precision offline. Neither weighs accuracy against offload or recompute cost. Cite both. |
| Stretch: precision weighted by how many requests share a prefix | **Unclaimed** | MORI evicts shared prefix blocks last (eviction, not precision). Allotrope lets methods opt out of prefix sharing. Nothing links quantization to reference count. |
| Reversible precision (promote a block back from an FP16 host copy) | **Minor differentiator** | Allotrope's conversions are one-way. |

## Papers checked

| Work | What it chooses among | Piece 1 | Piece 2 | Read |
| --- | --- | --- | --- | --- |
| [Downshift](https://arxiv.org/abs/2612.18060) (Dec 2026) | In-place INT8→INT4→K4V2 ladder; preemption only as fallback | No | No | Full |
| [Allotrope](https://arxiv.org/abs/2612.14202) (Dec 2026) | Platform for 9 mixed-precision KV methods in vLLM/SGLang; one-way conversions | Anticipated as future work (reverse direction) | No | Full |
| [TripleKV](https://arxiv.org/abs/2611.25112) (Nov 2026) | GPU / DRAM / SSD placement with tool-call prefetch; no quantization | No | No | Full |
| [MORI](https://arxiv.org/abs/2606.00866) (v2 Nov 2026) | Per program: GPU / CPU / drop-and-recompute; no quantization | No | No | Full |
| [Stint](https://arxiv.org/abs/2611.20106) (Nov 2026) | Offload snapshot if allocation succeeds, else recompute; H200 only | No | No | About 60% |
| [Penelope](https://arxiv.org/abs/2611.00391) (Nov 2026) | Keep / offload / recompute with cost models; no quantization | No | No | Earlier round |
| [ElasticKV](https://arxiv.org/abs/2609.33536) (Sep 2026) | FP16 on GPU, or 8 high bits on GPU + FP16 on CPU; no cost model | Partial, reverse | No | Most of full text |
| [EfficientAgent](https://arxiv.org/abs/2609.33762) (Sep 2026) | Offload vs recompute admission; ratio differs on 3090 / H20 / H800 | No | One axis only | Earlier round |
| [TierKV](https://arxiv.org/abs/2609.21172) (Sep 2026) | Mobile: FP16 sink / low-rank / flash offload; no recompute | No | No | Earlier round |
| Stony Brook, "Understanding and Optimizing KV-cache Management for Long-Context LLM Inference" (FSL-26-02, Aug 2026) | Per block: reload from DRAM/storage vs recompute, roofline cost model; 6 GPUs, 1,764 configs | No | **Partial: lossless two-action version** | Full |
| [KVServe](https://arxiv.org/abs/2605.13734) (May 2026) | Per request: compression profile for disaggregated transfer; best profile switches with bandwidth | No | Partial: network bandwidth, compression only | Full |
| [TokenFlow](https://arxiv.org/abs/2510.02758) (EuroSys '26) | Per request: offload vs recompute, online min(t_IO, t_recompute); 4090 / A6000 / H200 | No | No (never shows the flip) | Full |
| [CacheOPT](https://arxiv.org/abs/2503.13773) (2025) | Per request: swap vs recompute by offline threshold; A100 only | No | No | Full |
| [ARKV](https://arxiv.org/abs/2603.08727), [SpeCache](https://arxiv.org/abs/2503.16163), CacheGen, [ReKV](https://arxiv.org/abs/2611.08770), [Unified AI Gateway](https://arxiv.org/abs/2609.06940), InferCept, TensorRT-LLM NVFP4 host tier | Subsets of the actions, network transfer, or analytical only | No | No | Earlier round |
| KVTuner (ICML 2025), Kitty (MLSys 2026), MorphServe (MLSys 2026) | Offline per-layer precision; 2-bit format; weight quantization | No | No | Via citations or abstract |

## What changes in the plan

- **Headline:** lead with piece 1 and the precision-aware map, not "offload vs recompute flips across GPUs".
- **Baselines:** add TokenFlow's online offload-vs-recompute rule, and reproduce the Stony Brook crossing on our GPUs as the lossless special case of the map.
- **Possible base:** Allotrope (on vLLM/SGLang) could supply the in-place quantization actions in the stage 4 port instead of writing them from scratch.
- **Stretch worth promoting:** prefix-aware precision is unclaimed and cheap once prefix caching exists (stage 1). Decide after the stage 3 results.
- **Speed matters:** Downshift and Allotrope both appeared in Dec 2026, and Allotrope names offload as its next step. Post early and put out an arXiv preprint.

## Not yet checked

- MonoKV: not found under that name (possibly MosaicKV, alphaXiv 2607.00760, unchecked).
- Seen only as titles: arXiv 2610.28637 (learned KV retention), 2604.08426 (offloading for context-intensive tasks).
- SGLang HiCache and upstream LMCache docs, for any quantize-on-offload feature.
- Non-arXiv 2026 venues; Google Scholar and Semantic Scholar were not queried.
- The Stony Brook report's venue (its page says HotStorage '26, unconfirmed).
- Quotes came through a summarizing fetch tool; check the deciding sentences against the PDFs before citing them in a paper.
