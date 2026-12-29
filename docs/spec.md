# Transformer-to-Serving Project Plan

Nov 8, 2026 · @Leo Qian

Train a small GPT-style transformer from scratch, then build the system that serves it: a paged KV cache, a custom Triton attention kernel, and quantized, tiered KV memory. Each stage ships a working, benchmarked result on its own.

## Stages

Four stages, each a finished, benchmarked result. Stopping after any stage still leaves a complete piece of work.

| Stage | What you build | Runs on | Done when |
| --- | --- | --- | --- |
| 1. Train a transformer | GPT-style decoder (\~10–20M parameters), tokenizer, training loop | Mac (MPS) to debug; free Colab or Kaggle GPU for full runs | Validation loss plateaus and generated text is coherent |
| 2. Inference engine | KV cache, paged block table, continuous-batching scheduler | Mac for correctness; free GPU for benchmarks | Output matches naive generation token for token; throughput measured against a naive loop and Hugging Face `generate` |
| 3. Triton attention kernel | Decode-time attention over the paged KV cache | NVIDIA GPU only (free T4, rented for final numbers) | Matches PyTorch attention within tolerance; faster than PyTorch at long contexts |
| 4. Quantized, tiered KV | int8/int4 KV blocks, CPU offload tier, cost-model policy | Mac for logic; rented GPU for benchmarks | Adaptive policy beats each single strategy on at least one workload; results written up |

Stretch, once stage 2 works: speculative decoding, using a smaller stage 1 model as the draft.

## Stage specs

These are starting defaults, chosen so each stage fits free or cheap hardware. Change them once you see real numbers.

### Stage 1: train a transformer

- **Model:** decoder-only GPT, 6 layers, 6 heads, model width 384, context length 256 (about 10M parameters plus embeddings).
- **Data:** character-level Tiny Shakespeare first to debug the loop, then TinyStories with a GPT-2 BPE tokenizer (tiktoken).
- **Training:** AdamW, learning-rate warmup then cosine decay, gradient clipping, mixed precision on GPU.
- **Rule:** write the model and training code yourself (`model.py`, `train.py`); agents build data, eval, tests and plumbing. Use nanoGPT only to check your work, not to copy.
- **Output:** a saved checkpoint in a simple format that stage 2 loads directly.

### Stage 2: inference engine

- **Naive first:** a generation loop with a contiguous KV cache, so you have a correct baseline.
- **Paged KV cache:** fixed blocks of 16 tokens, a per-request block table, and a free-block list.
- **Scheduler:** continuous batching; admit new requests only when enough free blocks exist; when memory runs out, preempt the newest request and recompute it later.
- **Sampling:** greedy, temperature, and top-p.
- **Workload generator:** synthetic requests with varied prompt and output lengths, including bursts and shared prefixes.
- **Metrics:** time to first token, time per output token, throughput (tokens/s), and peak memory.

### Stage 3: Triton attention kernel

- **Start from** Triton's fused-attention tutorial, then write a decode-only kernel that reads keys and values through the block table.
- **Correctness:** compare against PyTorch `scaled_dot_product_attention` across batch sizes and context lengths; aim for differences within about 1e-2 in fp16.
- **Benchmark:** sweep context length from 512 to 8K tokens and plot latency against PyTorch.

### Stage 4: quantized, tiered KV

- **Quantization:** int8 per block with one scale per block, then int4. Measure the quality impact on validation loss.
- **CPU tier:** pinned host memory with asynchronous copies, prefetching blocks for the requests scheduled next.
- **Policy:** the keep / quantize / offload / recompute cost model from your [KV-cache research plan](https://claude.ai/code/artifact/8a67831f-97d6-487f-b439-4e7cebf6a81f).

## Workflow

You write the hard parts; agents handle everything around them. The model, the attention math, the scheduler logic and the kernel are where the learning is, so those stay yours. Tests, benchmarks, plumbing and review are where agents save time.

- **CLAUDE.md:** project goal, repo layout, coding conventions, and a rule that agents never edit the model or kernel files without asking.
- **Design docs:** one short doc per stage component, written before code. Agents read them; the reviewer checks against them.
- **Skills:** a `benchmark` skill that runs a fixed workload and appends results to a log, and a `design-doc` skill with your template.
- **Subagents:** a test writer, a benchmark runner, and a reviewer that compares each change to its design doc.
- **Git worktrees:** run independent pieces in parallel, such as kernel work in one tree while tests run in another, in separate tmux panes.
- **Hooks:** run the test suite before every commit.
- **Experiment log:** one line per run with date, config, result and what you learned. This becomes the source for your write-up.

## Compute and budget

Most of the work runs free; paid GPU time is only for final benchmarks, roughly tens of dollars in total.

| Where | Used for | Cost |
| --- | --- | --- |
| Your Mac (PyTorch MPS) | Stage 1 debugging, all engine and policy logic, unit tests | Free |
| Colab or Kaggle free GPU (T4) | Stage 1 full training runs, first kernel tests, early benchmarks | Free, with session and weekly limits |
| Rented GPU (A10 or A100 on Modal, RunPod or Lambda) | Final stage 3 and 4 benchmarks | Rough estimate: tens of dollars; check current rates |

Triton kernels need an NVIDIA GPU, so stage 3 can't run on the Mac. Before paying, ask whether Cornell or a host lab can give you GPU access.

## Reading list

Read each paper alongside its stage, and write one paragraph per paper: the problem it solves, what it assumes, and one question it leaves open.

- **Stage 1:** "Attention Is All You Need" (Vaswani et al.); the GPT-2 paper (Radford et al.); Karpathy's nanoGPT repo and "Let's build GPT" video, as a check on your own code.
- **Stage 2:** vLLM / PagedAttention (Kwon et al., SOSP 2023); Orca, the paper behind continuous batching (Yu et al., OSDI 2022); Sarathi-Serve, on scheduling prefill and decode together (Agrawal et al., OSDI 2024).
- **Stage 3:** FlashAttention (Dao et al.) and FlashAttention-2 (Dao); the official Triton tutorials, especially matrix multiplication and fused attention.
- **Stage 4:** KIVI, on 2-bit KV cache quantization; FlexGen, on offloading for inference; De Sa's ScaleSearch, Lin's DAK and Singh's Aqua, the papers you cited in your outreach emails.

## Timeline

Stage 1 targeted for late January 2027; stages 2 to 4 follow per the roadmap (Revision 6): stage 2 in February, stage 3 starting in March, stage 4 later.

These dates are targets, not deadlines. If the semester or the summer internship leaves less time, stages 3 and 4 slide later, and stopping after stage 2 still leaves a complete project.

## Risks and open questions

| Risk | What to do |
| --- | --- |
| Spring classes and the summer 2027 Amazon internship cut your weekly hours | Plan on 10–12 hours a week over winter break and fewer during the semester and the internship; push the later stages back rather than rushing them |
| Scope grows faster than you can build | Every stage ships on its own; stopping after stage 2 is still a complete project |
| Free GPU limits slow stage 1 or stage 3 | Keep models small; ask Cornell or a lab for GPU access; rent only for final numbers |
| Agents end up writing the hard parts | Keep the CLAUDE.md rule: the model, attention math, scheduler and kernel are yours |
| Stage 4 turns out not to be new research | It's still a strong portfolio piece; a host lab can point you to the open question |

**Open questions:**

- Settled: Amazon is a summer 2027 internship, not a January co-op, so spring hours depend on classes.
- Prof. Singh replied and proposed the Tunix caching project. If it goes ahead, should stage 4 shift toward it?
- Can you get GPU access through Cornell before renting?
