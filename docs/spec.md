# Transformer-to-Serving Project Plan

Nov 8, 2026 · re-scoped Dec 31, 2026 · updated from the plan validation Jan 1, 2027 · @Leo Qian

The project answers one measured question: **on a given GPU, should a KV-cache block stay in FP16, be quantized in place, be offloaded to CPU (FP16 or int4), or be dropped and recomputed?** Everything else exists to make that answer credible. A hand-written model becomes the engine's model file. The engine is the testbed, and a mixed-precision Triton kernel makes quantized blocks cheap to use. A five-action policy, measured on two GPU classes, is the centerpiece.

Source for this re-scope: the "Transformer to Serving standout rescope" research report (Dec 31, 2026). It builds on the "hiring signal" report from the day before. Corrected against an independent check, `notes/plan-validation.md`, which holds the sources and arithmetic for the figures below.

## What is and isn't new

Full check: `docs/novelty.md` (Dec 31, 2026, corrected from the validation).

**The claim:** one online decision, per block (per contiguous run for recompute) and covering running requests, that chooses among in-place quantization, FP16 *or* int4 CPU offload, and recompute priced explicitly, under one cost model with an accuracy term; plus a measured map of how that choice changes across GPU classes. No work found does all of this, which is an inference from the papers checked. The pieces are not new on their own.

- **Closest prior work: AdaptCache** ([2509.00105](https://arxiv.org/pdf/2509.00105)) **and EvicPress** ([2512.14946](https://arxiv.org/pdf/2512.14946)). Both already choose compression and storage tier together from one utility with a quality term. AdaptCache lacks in-place GPU quantization, recompute as a costed action, and per-block choice. EvicPress tests only token dropping. A reviewer could call this project an AdaptCache extension, so cite it first and use an AdaptCache-style utility as a baseline.
- **Downshift** ([2612.18060](https://arxiv.org/pdf/2612.18060), Dec 11, 2026) already does online, accuracy-calibrated in-place KV quantization (INT8 → INT4 → K4V2, damage as KL to BF16). Its host tier also holds INT4 pages, but at whatever precision they already had, not as a separate choice.
- **Allotrope** ([2612.14202](https://arxiv.org/pdf/2612.14202), Dec 2026) is the closest platform, and names pairing precision with offload as future work.
- **The cross-GPU map:** the lossless offload-vs-recompute flip was measured on two GPUs and simulated on six (Stony Brook, [FSL-26-02](https://www.fsl.cs.stonybrook.edu/docs/llm/amir26kvcache-rpe.pdf)). ReKV ([2611.08770](https://arxiv.org/pdf/2611.08770)) already shows a precision-aware flip with link speed, and Pareto Atlas ([2609.17863](https://arxiv.org/pdf/2609.17863)) shows the accuracy-aware winner changing across GPUs for whole-engine settings. A measured map over all of these actions was not found. "The best action depends on hardware" is not new by itself, and that report names quantization's effect on the crossover as future work, so this piece could be scooped.
- **Unclaimed stretch:** precision weighted by how many requests share a prefix.
- **Still to check:** FlexKV ([IEEE, Aug 2026](https://doi.org/10.1109/ICACTE71042.2026.11809488)), which switches between normal, quantized and offload modes; only its abstract was readable. Get the full text through Cornell before making the claim. Google Scholar, OpenReview and the 2026 conference programs were not searched in the validation.
- The hiring value doesn't depend on winning the novelty race. A clean, honest measurement study still shows the skills inference postings ask for.

## Stages

| Stage | Hours (est.) | Leo writes | Agents build | Done when |
| --- | --- | --- | --- | --- |
| 0. Learning core: bigram → small GPT in Qwen3 architecture → load Qwen3-0.6B weights | 10–15 (hard cap) | Model, attention, sampling | Data loader, training-loop harness, HF parity test | Greedy decoding matches Hugging Face token for token on Qwen3-0.6B (fp32, CPU as the reference) |
| Go/no-go gate: standalone microbenchmarks | 3–5 | The decision | Microbenchmark scripts | The decision rule below is applied to measured numbers and the result is recorded |
| 1. Engine: KV cache, paged blocks, continuous batching, prefix caching | 45–60 | Block manager, scheduler | Trace replay, benchmark harness, CI | Within a stated % of nano-vllm and vLLM on the same GPU and trace, with matched settings |
| 2. Mixed-precision paged decode kernel in Triton (FP16/int8/int4 per block, dequant fused) | 20–25 | Kernel | Correctness fuzzing, microbenchmarks | Matches PyTorch within tolerance; reported as % of memory-bandwidth roofline, compared with PyTorch, FlashInfer and vLLM's Triton int8/int4 kernels (no claim to beat FlashInfer) |
| 3. Five-action policy with a calibrated cost model: keep / Q8 / Q4 / CPU-FP16 or CPU-Q4 / recompute | 45–50 | Cost model, policy, damage table | Microbenchmarks per GPU, sweep runner, plots | Beats single-action baselines on two GPU classes; decision-flip map published |
| 4. Upstream vLLM PR in spring; vLLM port of the CPU-tier subset in September | 5 in spring (port: 10–15 in September) | Upstream fix, policy port | Bench configs | One vLLM PR open in February; plugin released by the end of October |
| Write-ups (3 posts) | 20 | All prose and analysis | Figures | Published worklog series |
| **Total before summer** | **148–180** | | | |

Jan 15 to May 21 at 8–10 hours a week gives about 145–180 hours, so the plan fits only because the first cut below is already taken. The high end leaves no slack.

**Cut:** speculative decoding. Revisit only as "speculative decoding × *distributed* KV", which a survey ([2607.02574](https://arxiv.org/pdf/2607.02574)) names as a design gap.

**Cut order if hours run short** (fixed now): vLLM port (already deferred to September) → shared-prefix extension → H100 point → kernel tuning (keep a correct fused kernel) → int4 (keep int8) → second GPU class. This order protects the measured study. Stage 0 never grows past 15 hours.

**Never cut:** the vLLM/nano-vllm baseline, the repeated-run benchmark protocol, and the write-ups.

## Stage specs

Starting defaults; change them once real numbers come in.

### Stage 0: learning core (Mac only, no rented GPU)

- **Bigram first** on character-level Tiny Shakespeare, against the existing `t2s.data` / `t2s.eval` contract: `model(x)` takes int64 `(B, T)` and returns logits `(B, T, vocab_size)`.
- **Small GPT in the Qwen3/Llama architecture:** RoPE, grouped-query attention, RMSNorm, SwiGLU. Train briefly on the toy corpus to check the loop learns. No long runs, no custom tokenizer, no scaling studies.
- **Load Qwen3-0.6B weights into the same code** and check greedy decoding against Hugging Face `transformers`. From then on, this file is the model the engine serves. Qwen3-1.7B (Apache-2.0, 28 layers, 8 KV heads, 32K context) is the second model for stage 3.
- **Parity rule:** run in fp32 with CPU as the reference, then check MPS against CPU. In the validation's random-tensor test at these attention shapes, MPS fp32 matched CPU to under 1e-6 while fp16 was off by about 2e-3. PyTorch has an open report of wrong fp32 matmul on MPS ([#193487](https://github.com/pytorch/pytorch/issues/193487)).
- **Porting traps:**
  - Head dim is 128, not hidden size / heads. Qwen3-1.7B hides this bug.
  - The q/k RMSNorm comes before RoPE.
  - The embeddings are tied to the output head.
  - Hugging Face defaults to `do_sample: true`, so turn sampling off.
- **Dependency:** add `transformers` as a dev dependency during stage 0, for the parity test only.
- **Rule:** write the model and training code yourself (`model.py`, `train.py`); agents build data, eval, tests and plumbing. Use nanoGPT and the HF implementation only to check your work, not to copy.
- **Why a 10M model can't carry the research:** its KV cache is tiny and recompute is nearly free, so policy results need Qwen3-0.6B/1.7B.

### Go/no-go gate: before stage 3, right after stage 0

Spend 3–5 hours of Leo's time on standalone microbenchmarks before building toward the policy. Two unmeasured numbers decide whether it is worth building. `scripts/kv_budget.py` predicts that on link time alone, reloading one block beats recomputing it on both a 4090 and an L4. The choice flips if each reload also pays a fixed cost, and then at a different run length on each GPU. Charging the copy-out to CPU also moves the balance toward recompute.

**Measure** (Qwen3-0.6B):

- Fixed cost and time of reload and of recompute, by run length, on an RTX 4090 and an L4, with at least 3 repeats. Time the copy-out to CPU too, and report break-even with and without it.
- Accuracy damage of int4 and int8 KV: KL to FP16, and accuracy on all 1,319 GSM8K test questions. Use the same prompts and greedy decoding for every format, compare question by question with FP16, and report a confidence interval.
- Test the int4 formats stage 2 will choose between, with and without rotation, and record which ones pass. If stage 2 ends up with a different format, run Test B again on it.

**Decision rule** (fixed before running):

- **Test A, costs.** Break-even length is the longest run from position 0 that is faster to recompute than to reload in FP16, not counting the copy-out. Pass if it is at least 256 tokens on the 4090 **and** differs by at least 2× between the 4090 and the L4.
- **Test B, accuracy.** Pass if at least one int4 format loses at most 3 GSM8K points against FP16. The measured loss decides, here and for int8 below; the confidence interval and KL are reported next to it.

| Result | Decision |
| --- | --- |
| A and B pass | **Go:** build stage 3 as written |
| A passes, B fails, int8 loses at most 1 point | **Change:** use int8 wherever the plan says int4 |
| A passes, B fails, int8 loses more than 1 point | **Stop** |
| A fails, B passes | **Change:** build the policy, but make the map about precision and link speed, with the H100 as the second GPU (so it can no longer be cut) |
| A and B fail | **Stop** |

**Stop** means no policy: publish the measured costs as a negative result and put the hours into the engine and kernel.

Standalone reload costs are a best case, because a busy engine adds scheduling delay. Measure them again inside the engine at the start of stage 3.

### Stage 1: engine at parity

- **Naive first:** a generation loop with a contiguous KV cache as the correctness baseline.
- **Paged KV cache:** fixed-size blocks (16 tokens by default, configurable), a per-request block table, a free-block list, and prefix caching (shared-prefix blocks with reference counts).
- **Scheduler:** continuous batching; admit only when enough free blocks exist; preempt the newest request and recompute it later when memory runs out (this is the "recompute" baseline for stage 3).
- **Sampling:** greedy, temperature, top-p.
- **Baselines:** nano-vllm and vLLM (pinned commit) on the same GPU and trace.
- **What parity with nano-vllm means:** block size and sampling are matched. nano-vllm needs blocks in multiples of 256 and refuses greedy sampling, so both engines run 256-token blocks, the same near-greedy temperature and the same fixed output lengths. It has an offline API and no latency metrics, so our harness does the timing.
- **Metrics:** p50/p99 TTFT, TPOT and ITL, throughput, goodput at a stated SLO, peak memory.

### Stage 2: mixed-precision paged decode kernel

- **Decide the int4 format first.** vLLM's int4 kernel rotates K, V and the query (Hadamard) before packing, so its int4 blocks can't simply be mixed with FP16 or int8 blocks in one attention call. Either pick an int4 format without the rotation, or handle rotated and plain blocks separately. In-place int8 → int4 demotion depends on the same choice.
- **Start from vLLM's Triton int8 and int4 KV kernels** ([int4 source](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/attention/ops/int4_per_token_head.py)), which already dequantize inside paged attention with one dtype per engine, and use them as baselines. Then write a decode-only kernel that reads K/V through the block table with a precision per block.
- Triton has no macOS wheel, so this stage needs a Linux GPU box from day one. It has no int4 type either: store uint8 and unpack with shift and mask.
- Each block carries a precision tag (FP16, int8, int4) with per-block scales; dequantization happens inside attention, so an int4 block reloaded from CPU is used directly without expanding it to FP16 first.
- **Correctness:** fuzz against PyTorch `scaled_dot_product_attention` across batch sizes, context lengths and precision mixes; about 1e-2 tolerance in fp16.
- **Benchmark:** sweep context 512 to 32K; report % of memory-bandwidth roofline. Triton trails state-of-the-art kernels, so the claim is "correct, fused, X% of roofline", never "fastest".

### Stage 3: five-action policy (the centerpiece)

- **Actions:** keep FP16 on GPU; quantize in place to int8 or int4; offload to CPU as FP16 or int4; drop and recompute.
- **Unit:** precision and placement are chosen per block. Recompute is chosen per contiguous run of blocks. Recompute can't be a single-block action: one pass reads all the weights, and it needs every earlier block present.
- **Cost model:** calibrated per GPU from microbenchmarks. Each action has a fixed cost plus a cost that grows with run length, and offload also pays for the copy-out to CPU. Inputs are link bandwidth, recompute cost by position, and kernel cost by precision, plus an accuracy term from a damage table (KL to FP16, following Downshift).
- **Split runs:** consider recomputing the head of a run while reloading its tail, since early tokens are the cheapest to recompute. The Stony Brook report argues for splitting.
- **The map:** run length is the main axis, across GPU classes. Link speed is a second, controlled axis, because the 4090 and L4 share the same nominal PCIe Gen 4 link.
- **Baselines (four):** vLLM recompute; vLLM offload; a Downshift-style quantize-only ladder; an AdaptCache-style utility. Single-action modes of our own engine are compared too. Reproduce the Stony Brook reload-vs-recompute crossing on our GPUs as the lossless special case of the map.
- **Key ablation:** calibrate on GPU A, deploy on GPU B.
- **Stretch:** fan-out extension that weights shared-prefix blocks by reference count, so hot shared prefixes are never quantized.

### Stage 4: vLLM port and upstream PR

- **Spring: one upstream PR only.** The port waits until September.
- **What a plugin can do:** vLLM's `CachePolicy`, `SecondaryTierManager` and `OffloadingSpec` (marked experimental) load by module path with no fork. A custom `OffloadingSpec` controls CPU-tier placement, and can choose a cut point: load the head of a prompt from CPU and recompute the tail.
- **What it can't do:** quantize in place on the GPU, recompute arbitrary blocks, or recompute the head while loading the tail. The tail is the expensive part to recompute, so recompute may rarely win there.
- **Port offload placement first,** then possibly an int4 host tier. That tier needs a custom worker and buffers, and must expand blocks to the engine's dtype on load. Allotrope (on vLLM/SGLang) may supply the in-place quantization actions.
- **Version:** choose one vLLM version when the port starts, then pin it. v0.36.0 (Dec 25, 2026) already changed the offload base classes from v0.35.0.
- **Upstream ladder:** pick a new `bench` or `[KV Offload]` beginner issue in February → a `[KV Offload]` bug → the policy itself. Of vLLM PRs opened in the past year, 42% have merged, or 59% of those decided. A first-timer's rate is probably lower.

## Benchmark protocol

Strict enough that reviewers can't pick it apart.

- Pin vLLM commit, driver, CUDA version; record PCIe generation and width (`nvidia-smi -q`) on every box, under load, because the values can drop when the GPU is idle.
- **Primary workload:** synthetic multi-turn chat with prefix reuse, at contexts up to 32K. The SemiAnalysis Weka trace is dropped: its median request is 88.8K tokens, and it holds hashes rather than text. Add a **no-reuse ShareGPT control** to show where the policy can't help.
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

About **$150–350 for the whole spring** (estimate), including the H100 hours. Modal's free $30 a month covers part of it.

| Where | Used for |
| --- | --- |
| Mac (PyTorch MPS) | Stage 0; engine and policy logic; unit tests |
| RTX 4090 (Vast.ai about $0.43/hr, Runpod about $0.89/hr) | Development GPU for stages 1–3; half of the base pair for the gate and the map |
| L4 (Runpod/Modal about $0.69–0.74/hr) | The other half of the base pair |
| H100 (about 15 hours at $2.69–4.39/hr, so $40–66) | Third point on the map, with a faster link and far more compute; headline numbers on the models vLLM's blogs use |

Avoid Kaggle and Colab for this: vLLM dropped V100 support, and T4 is supported but slow. Ask Cornell or a host lab for GPU access before renting.

## Reading list

One paragraph per paper: the problem, what it assumes, one open question.

- **Stage 0:** "Attention Is All You Need"; the GPT-2 paper; RoFormer (RoPE); GQA (Ainslie et al.); the Qwen3 technical report; nanoGPT and "Let's build GPT" as a check.
- **Stage 1:** vLLM / PagedAttention (SOSP 2023); Orca (OSDI 2022); Sarathi-Serve (OSDI 2024); the nano-vllm and Mini-SGLang code.
- **Stage 2:** FlashAttention and FlashAttention-2; KIVI; the Triton tutorials (matmul, fused attention); vLLM's Triton int8/int4 KV kernels.
- **Stage 3:** AdaptCache (2509.00105); EvicPress (2512.14946); ReKV (2611.08770); Pareto Atlas (2609.17863); Downshift (2612.18060); Allotrope (2612.14202); TokenFlow (EuroSys '26); the Stony Brook KV-cache report (FSL-26-02); KVTuner (ICML 2025); EfficientAgent (2609.33762); InferCept; Penelope (2611.00391); ARKV (2603.08727); TierKV (2609.21172); SpeCache; CacheGen; survey 2607.08057 (open problem C5, cited as motivation only); Singh's Aqua.

## Timeline

Assumes about 8–10 hours a week in spring. The windows from Jan 15 to May 21 total **148–180 hours**, the same as the stage table. That fits the 145–180 hours available with the vLLM port deferred, and fails at 5–6 hours a week, which is why the cut order above is fixed.

| Window | Hours | Work | Exit artifact |
| --- | --- | --- | --- |
| Dec 31 – Jan 14 | ~0–3 | Meta AI-native coding round comes first. Bigram only as a short break. Email Prof. Singh to book a late-January meeting | Interview done; meeting booked |
| Jan 15 – Jan 30 | 13–20 | Stage 0: small GPT in Qwen3 architecture; load Qwen3-0.6B; HF parity (10–15 h). Then the go/no-go gate on a 4090 and an L4 (3–5 h). Meet Singh; decide on Tunix; set up CS 4999 if applicable | Parity test passing; go/no-go decision recorded; mentor decision |
| Jan 31 – Mar 15 | 50–65 | Stage 1 engine and benchmark harness; first numbers vs nano-vllm and vLLM on a 4090 (45–60 h). One upstream vLLM PR in February (5 h). Re-run the novelty check; read FlexKV | Engine at stated parity; PR open; novelty memo |
| Mar 16 – Apr 5 | 26–31 | Stage 2 kernel: int4 format decision, int8, then int4; roofline % (20–25 h). Post 1 (6 h) | Kernel benchmark; post 1 live |
| Apr 6 – May 11 | 45–50 | Stage 3: re-measure costs in the engine; policy; four baselines; multi-turn replay; accuracy table; flip map, with the H100 point and the link-speed axis; cross-GPU calibration | Policy vs baselines; flip map |
| May 12 – May 21 | 14 | Posts 2 and 3. Workshop draft only if a mentor is in and results hold | Posts 2–3; one-command benchmark |
| Summer 2027 | ≤2/week | Internship first; answer issues; PR review continues | — |
| Sep 1 – Oct 31 | 6–8/week | vLLM port (10–15 h) and plugin release; arXiv preprint; NeurIPS workshop submission; group paper if in a lab; CRA nomination with a faculty letter | Preprint; plugin; nomination |

These are targets, not deadlines. If a mentor collaboration starts, its deadlines replace the post schedule rather than adding to it.

## Workflow

By default Leo writes the hard parts and agents handle everything around them. The model, attention math, scheduler, kernel, cost model and policy are his, and he can hand any of them to an agent. Tests, benchmarks, harnesses, plumbing and review go to agents. The AI-native loop (spec → plan → agent build → fresh review → close-out) runs every task; see `AGENTS.md` and `docs/tasks/`.

- **Specs:** one per task in `docs/tasks/NN-<name>.md`; every acceptance criterion names the command that checks it.
- **Ownership:** agents edit `model.py`, `train.py`, and the scheduler, kernel and policy files only when Leo asks, and the PR says who wrote what. The rule is in `AGENTS.md`.
- **Experiment log:** one line per run with date, config, hardware, result and what was learned. It is the source for the posts.

### How each stage is built

Each stage runs through the loop above and has one or more named drills, so the work also builds AI-native skills.

| Stage | Leo writes | Agents build | Drill | Check that proves it |
| --- | --- | --- | --- | --- |
| 0 | Model, training loop, weight loading | HF parity test | Write the parity criteria before any code exists | The test passes for Hugging Face against itself, and fails when one weight tensor is zeroed. It compares logits within a stated fp32 tolerance as well as tokens |
| Gate | The go/no-go decision | Microbenchmark scripts | Split the microbenchmarks across agents, then re-derive one number by hand | The hand-derived number is within 10% of the script's |
| 1 | Block manager, scheduler | Fuzz tests, trace replay, benchmark harness | (a) Plant a bug in the block manager. (b) List what could make the benchmark comparison unfair before accepting it | (a) The agent's tests fail with the bug and pass without it. (b) Every listed item is matched, or disclosed next to the result |
| 2 | Kernel | Correctness fuzzing, microbenchmarks | Write the kernel yourself, get a fresh review, and accept or reject each finding with a reason | Every finding has a written decision, and the fuzz tests pass |
| 3 | Cost model, policy, damage table | Sweep runner, plots | Set stop conditions, a spend limit and checks before any long sweep | A dry run stops itself at a deliberately low limit |
| 4 | Upstream fix, policy port | Bench configs | Reproduce the upstream issue before asking an agent for a fix | The new test fails on upstream `main` and passes on the branch |

## Risks and open questions

| Risk | What to do |
| --- | --- |
| The space is closing fast (Downshift and Allotrope both appeared in Dec 2026; Allotrope names offload, and the Stony Brook report names quantization, as future work) | Re-run the novelty check in February (`docs/novelty.md`); post early; arXiv preprint as the defense against being scooped |
| The fixed cost per reload is unmeasured, and it decides whether recompute ever wins | Measure it at the gate, before building the policy; re-measure in the engine |
| Stages 2 and 3 may overrun: mixing int4 per block is likely to, and stage 3's 45–50 h is an estimate for four baselines (the validation expected 60–80 h with all of them) | Follow the fixed cut order; don't add baselines |
| int4 KV may damage small models badly | Measure GSM8K and KL at the gate; fall back to int8 by the decision rule |
| The effect may not appear in every regime | Memory pressure itself is easy: a 24 GB card fills at about 5 requests of 32K tokens in FP16 on Qwen3-0.6B. Report the no-reuse control and any negative result honestly |
| Spring classes and the summer internship cut hours | Follow the fixed cut order; never cut the baseline, protocol or write-ups |
| vLLM API churn breaks the port | Pin one vLLM version |
| Agents end up writing the hard parts | Ownership rule in `AGENTS.md`; each post's "how this was built" section shows which decisions were Leo's |

**Open questions:**

- Prof. Singh proposed the Tunix caching project; undecided until the late-January meeting. If Leo takes it, stages 0–2 stay the personal learning and hiring track and stage 3 is reframed around rollout caching (the cost model and policy carry over; the Triton kernel and CUDA measurements don't). If not, stage 3 is the pitch to Singh or another ML-infra mentor as it stands.
- Can Cornell or a host lab provide GPU access before renting?
- CapacityBench stays a separate paper either way.
