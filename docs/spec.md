# Transformer-to-Serving Project Plan

Nov 8, 2026 · re-scoped Dec 31, 2026 · @Leo Qian

The project answers one measured question: **on a given GPU, should a KV-cache block stay in FP16, be quantized in place, be offloaded to CPU (FP16 or int4), or be dropped and recomputed?** Everything else exists to make that answer credible. A hand-written model becomes the engine's model file. The engine is the testbed, and a mixed-precision Triton kernel makes quantized blocks cheap to use. A five-action policy, measured on two GPU classes, is the centerpiece.

Source for this re-scope: the "Transformer to Serving standout rescope" research report (Dec 31, 2026). It builds on the "hiring signal" report from the day before.

## What is and isn't new

Full check: `docs/novelty.md` (about 20 systems, Dec 31, 2026).

- **Closest prior work: Downshift** (arXiv 2612.18060, Dec 11, 2026). It already does online, accuracy-calibrated in-place KV quantization (INT8 → INT4 → K4V2, damage as KL to BF16), with offload and recompute only as fallbacks. So "a cost model over int8/int4 with an accuracy term" is **not** new. Allotrope (2612.14202, Dec 2026) is the closest platform and names pairing precision with offload as its future work. Every write-up cites both.
- **Unclaimed:** int4 CPU offload chosen per block alongside in-place quantization and recompute, with one cost model that includes an accuracy term.
- **Narrowed:** the cross-GPU map. The lossless offload-vs-recompute flip across GPUs is already measured on six GPUs (Stony Brook, FSL-26-02), so the map is new only over the full action space with precision and accuracy, e.g. where int4 offload beats FP16 offload because PCIe is the bottleneck.
- **Unclaimed stretch:** precision weighted by how many requests share a prefix.
- **Still to check:** MonoKV (not found), two papers seen only as titles, SGLang HiCache and LMCache docs, non-arXiv venues.
- The hiring value doesn't depend on winning the novelty race. A clean, honest measurement study still shows the skills inference postings ask for.

## Stages

| Stage | Hours (est.) | Leo writes | Agents build | Done when |
| --- | --- | --- | --- | --- |
| 0. Learning core: bigram → small GPT in Qwen3 architecture → load Qwen3-0.6B weights | 10–15 (hard cap) | Model, attention, sampling | Data loader, training-loop harness, HF parity test | Greedy decoding matches Hugging Face token for token on Qwen3-0.6B |
| 1. Engine: KV cache, paged blocks, continuous batching, prefix caching | 30–35 | Block manager, scheduler | Trace replay, benchmark harness, CI | Within a stated % of nano-vllm and vLLM on the same GPU and trace |
| 2. Mixed-precision paged decode kernel in Triton (FP16/int8/int4 per block, dequant fused) | 20–25 | Kernel | Correctness fuzzing, microbenchmarks | Matches PyTorch within tolerance; reported as % of memory-bandwidth roofline, compared with PyTorch and FlashInfer (no claim to beat FlashInfer) |
| 3. Five-action policy with a calibrated cost model: keep / Q8 / Q4 / CPU-FP16 or CPU-Q4 / recompute | 35–45 | Cost model, policy, damage table | Microbenchmarks per GPU, sweep runner, plots | Beats single-action baselines on two GPU classes; decision-flip map published |
| 4. vLLM port of the CPU-tier subset + upstream PR | 10–15 in spring | Policy port | Bench configs | One vLLM PR open in February; plugin released by September |
| Write-ups (3 posts) | ~20 | All prose and analysis | Figures | Published worklog series |

**Cut:** speculative decoding. Revisit only as "speculative decoding × tiered KV", which a survey names as unmeasured.

**Cut order if hours run short** (fixed now): vLLM port (defer to September) → fan-out extension → second GPU class → int4 (keep int8) → kernel tuning (keep a correct fused kernel). Stage 0 never grows past 15 hours.

**Never cut:** the vLLM/nano-vllm baseline, the repeated-run benchmark protocol, and the write-ups.

## Stage specs

Starting defaults; change them once real numbers come in.

### Stage 0: learning core (Mac only, no rented GPU)

- **Bigram first** on character-level Tiny Shakespeare, against the existing `t2s.data` / `t2s.eval` contract: `model(x)` takes int64 `(B, T)` and returns logits `(B, T, vocab_size)`.
- **Small GPT in the Qwen3/Llama architecture:** RoPE, grouped-query attention, RMSNorm, SwiGLU. Train briefly on the toy corpus to check the loop learns. No long runs, no custom tokenizer, no scaling studies.
- **Load Qwen3-0.6B weights into the same code** and check greedy decoding against Hugging Face `transformers`. From then on, this file is the model the engine serves. Qwen3-1.7B (Apache-2.0, 28 layers, 8 KV heads, 32K context) is the second model for stage 3.
- **Rule:** write the model and training code yourself (`model.py`, `train.py`); agents build data, eval, tests and plumbing. Use nanoGPT and the HF implementation only to check your work, not to copy.
- **Why a 10M model can't carry the research:** its KV cache is tiny and recompute is nearly free, so policy results need Qwen3-0.6B/1.7B.

### Stage 1: engine at parity

- **Naive first:** a generation loop with a contiguous KV cache as the correctness baseline.
- **Paged KV cache:** fixed blocks of 16 tokens, a per-request block table, a free-block list, and prefix caching (shared-prefix blocks with reference counts).
- **Scheduler:** continuous batching; admit only when enough free blocks exist; preempt the newest request and recompute it later when memory runs out (this is the "recompute" baseline for stage 3).
- **Sampling:** greedy, temperature, top-p.
- **Baselines:** nano-vllm and vLLM (pinned commit) on the same GPU and trace.
- **Metrics:** p50/p99 TTFT, TPOT and ITL, throughput, goodput at a stated SLO, peak memory.

### Stage 2: mixed-precision paged decode kernel

- Start from Triton's fused-attention tutorial, then write a decode-only kernel that reads K/V through the block table.
- Each block carries a precision tag (FP16, int8, int4) with per-block scales; dequantization happens inside attention, so an int4 block reloaded from CPU is used directly without expanding it to FP16 first.
- **Correctness:** fuzz against PyTorch `scaled_dot_product_attention` across batch sizes, context lengths and precision mixes; about 1e-2 tolerance in fp16.
- **Benchmark:** sweep context 512 to 32K; report % of memory-bandwidth roofline. Triton trails state-of-the-art kernels, so the claim is "correct, fused, X% of roofline", never "fastest".

### Stage 3: five-action policy (the centerpiece)

- **Actions per block:** keep FP16 on GPU; quantize in place to int8 or int4; offload to CPU as FP16 or int4; drop and recompute.
- **Cost model:** calibrated per GPU from microbenchmarks (PCIe bandwidth, recompute cost by position, kernel cost by precision) plus an accuracy term from a per-layer damage table (KL to FP16, following Downshift).
- **Baselines:** vLLM default preempt-and-recompute; vLLM native offload (LRU, ARC); LMCache; static FP8/INT8 KV; a Downshift-style quantize-only ladder; a TokenFlow/EfficientAgent-style online offload-vs-recompute rule; an offline ILP oracle as the upper bound. Reproduce the Stony Brook reload-vs-recompute crossing on our GPUs as the lossless special case of the map.
- **Key ablation:** calibrate on GPU A, deploy on GPU B.
- **Stretch:** fan-out extension that weights shared-prefix blocks by reference count, so hot shared prefixes are never quantized.

### Stage 4: vLLM port and upstream PR

- vLLM's plugin points (`CachePolicy`, `SecondaryTierManager`, `OffloadingSpec`, v0.35.0) load by module path with no fork, but they cover only the CPU tier, not in-place quantization or recompute. Port the cost-aware CPU-tier subset, possibly with an int4 host tier. Allotrope (on vLLM/SGLang) may supply the in-place quantization actions. Pin one vLLM version (the API changes often).
- **Upstream ladder:** claim a `bench` or `[KV Offload]` beginner issue in February → a `[KV Offload]` bug → the policy itself. Expect slow review (about 21% of vLLM PRs merge, about a month to close).

## Benchmark protocol

Strict enough that reviewers can't pick it apart.

- Pin vLLM commit, driver, CUDA version; record PCIe generation and width (`nvidia-smi -q`) on every box.
- Replay multi-turn or agentic traces with prefix reuse (SemiAnalysis Weka trace through AIPerf, or synthetic multi-turn chat). Add a **no-reuse ShareGPT control** to show where the policy can't help.
- Sweep concurrency past the point where GPU KV memory runs out.
- Reset caches between runs (repeated runs hit the prefix cache and inflate throughput).
- At least 3 repeats with confidence intervals.
- Accuracy alongside speed: LongBench and RULER at 8K–32K, GSM8K, KL to FP16.

## Deliverables

- **Repo** with a one-command benchmark and a pinned hardware spec.
- **Three posts:** (1) from bigram to a paged engine at nano-vllm parity; (2) the kernel worklog; (3) "When should a KV block be quantized, offloaded or recomputed?" Each includes a short "how this was built" section: the specs, and the decisions that were Leo's rather than the agents'.
- **One vLLM PR**, started in February.
- **arXiv preprint** by fall 2027, plus a NeurIPS 2027 workshop submission. Co-authorship on a group paper (ASPLOS/EuroSys/MLSys 2028) if this becomes supervised research.
- **Launch:** results table at the top of the post, X thread, HN, GPU MODE Discord, direct emails to specific engineers.

## Compute and budget

About **$150–350 for the whole spring** (estimate). Modal's free $30 a month covers part of it.

| Where | Used for |
| --- | --- |
| Mac (PyTorch MPS) | Stage 0; engine and policy logic; unit tests |
| RTX 4090 (Vast.ai about $0.43/hr, Runpod about $0.89/hr) | Development GPU for stages 1–3 |
| L4 or A100 (Runpod/Modal about $0.69–0.74/hr for L4; Vast.ai about $0.65/hr for A100) | Second GPU class for the decision-flip map |
| H100 (a few hours) | Reproducing headline numbers on the models vLLM's blogs use |

Avoid Kaggle and Colab for this: vLLM dropped V100 support and T4 support is unconfirmed. Ask Cornell or a host lab for GPU access before renting.

## Reading list

One paragraph per paper: the problem, what it assumes, one open question.

- **Stage 0:** "Attention Is All You Need"; the GPT-2 paper; RoFormer (RoPE); GQA (Ainslie et al.); the Qwen3 technical report; nanoGPT and "Let's build GPT" as a check.
- **Stage 1:** vLLM / PagedAttention (SOSP 2023); Orca (OSDI 2022); Sarathi-Serve (OSDI 2024); the nano-vllm and Mini-SGLang code.
- **Stage 2:** FlashAttention and FlashAttention-2; KIVI; the Triton tutorials (matmul, fused attention).
- **Stage 3:** Downshift (2612.18060); Allotrope (2612.14202); TokenFlow (EuroSys '26); the Stony Brook KV-cache report (FSL-26-02); KVTuner (ICML 2025); EfficientAgent (2609.33762); InferCept; Penelope (2611.00391); ARKV (2603.08727); TierKV (2609.21172); SpeCache; CacheGen; survey 2607.08057 (open problem C5, cited as motivation only); Singh's Aqua.

## Timeline

Assumes about 8–10 hours a week in spring; the plan totals about 130–160 hours before summer. It fits at 8–10 hours a week and fails at 5–6, which is why the cut order above is fixed.

| Window | Hours | Work | Exit artifact |
| --- | --- | --- | --- |
| Dec 31 – Jan 14 | ~0–3 | Meta AI-native coding round comes first. Bigram only as a short break. Email Prof. Singh to book a late-January meeting | Interview done; meeting booked |
| Jan 15 – ~Jan 25 | 12–18 | Stage 0: small GPT in Qwen3 architecture; load Qwen3-0.6B; HF parity. Meet Singh; decide on Tunix; set up CS 4999 if applicable | Parity test passing; mentor decision |
| Late Jan – Feb 28 | 35–40 | Stage 1 engine and benchmark harness; first numbers vs nano-vllm and vLLM on a 4090. Claim a vLLM beginner issue. Literature check of the eight unread papers | Engine at stated parity; PR open; novelty memo |
| March | 30–35 | Stage 2 kernel (int8, then int4); roofline %. Post 1 | Kernel benchmark; post 1 live |
| April | 35–40 | Stage 3: microbenchmarks on two GPU classes; policy; baselines; agentic trace replay; accuracy table | Policy vs baselines; first flip map |
| May 1 – ~May 21 | 20–25 | Ablations (cross-GPU calibration), negative regime. Posts 2 and 3. Workshop draft only if a mentor is in and results hold | Posts 2–3; one-command benchmark |
| Summer 2027 | ≤2/week | Internship first; answer issues; PR review continues | — |
| Sep 1 – Oct 31 | 6–8/week | vLLM plugin release; arXiv preprint; NeurIPS workshop submission; group paper if in a lab; CRA nomination with a faculty letter | Preprint; plugin; nomination |

These are targets, not deadlines. If a mentor collaboration starts, its deadlines replace the post schedule rather than adding to it.

## Workflow

Leo writes the hard parts; agents handle everything around them. The model, attention math, scheduler, kernel, cost model and policy stay his. Tests, benchmarks, harnesses, plumbing and review go to agents. The AI-native loop (spec → plan → agent build → fresh review → close-out) runs every task; see `AGENTS.md` and `docs/tasks/`.

- **Specs:** one per task in `docs/tasks/NN-<name>.md`; every acceptance criterion names the command that checks it.
- **Ownership:** a hook blocks agents from editing `model.py` and `train.py`; extend it to the scheduler, kernel and policy files as they appear.
- **Experiment log:** one line per run with date, config, hardware, result and what was learned. It is the source for the posts.

## Risks and open questions

| Risk | What to do |
| --- | --- |
| The space is closing fast (Downshift and Allotrope both appeared in Dec 2026; Allotrope names offload as its next step) | Re-run the novelty check in February (`docs/novelty.md`); post early; arXiv preprint as the defense against being scooped |
| Small models may not show the effect | Use 32K contexts and high concurrency to create memory pressure; report the negative regime honestly |
| Spring classes and the summer internship cut hours | Follow the fixed cut order; never cut the baseline, protocol or write-ups |
| vLLM API churn breaks the port | Pin one vLLM version |
| Agents end up writing the hard parts | Ownership hook; each post's "how this was built" section shows which decisions were Leo's |

**Open questions:**

- Prof. Singh proposed the Tunix caching project; undecided until the late-January meeting. If Leo takes it, stages 0–2 stay the personal learning and hiring track and stage 3 is reframed around rollout caching (the cost model and policy carry over; the Triton kernel and CUDA measurements don't). If not, stage 3 is the pitch to Singh or another ML-infra mentor as it stands.
- Can Cornell or a host lab provide GPU access before renting?
- CapacityBench stays a separate paper either way.
