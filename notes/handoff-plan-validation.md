# Handoff: validate the re-scoped plan

Dec 31, 2026 · from the planning chat to Claude Code

## Context

Leo re-scoped Transformer-to-Serving on Dec 31 (`docs/spec.md`). The plan rests on two research reports written by AI research agents:

- `docs/research/hiring-signal.md` (Dec 30): is the project hirable and current.
- `docs/research/standout-rescope.md` (Dec 31): how to make it stand out; the source of the new spec.
- `docs/novelty.md` (Dec 31): a closer check of eight papers the second report hadn't read.

Nobody has checked these independently. Agents wrote them, and agents get citations, numbers and API names wrong. Your job is to be the fresh reviewer: assume nothing in them is right until you have checked it.

Where things stand: tasks 00 and 01 are merged. Leo writes the bigram model next (`src/t2s/model.py`, his file), then Rep 2. His Meta final round is on **Jan 14** and comes first, so keep this task bounded.

## Task

Check whether the plan in `docs/spec.md` is correct, feasible and actually new. Report; don't change the plan.

1. **Claims.** For every checkable fact in `docs/spec.md` and `docs/novelty.md`, open the source and mark it confirmed, wrong (with the correct value) or unverifiable. Cover at least:
   - What Downshift (arXiv 2612.18060) does and doesn't do, and the EfficientAgent (2609.33762) offload/recompute ratios.
   - vLLM's KV offloading plugin points (`CachePolicy`, `SecondaryTierManager`, `OffloadingSpec`) in v0.35.0, and whether they really cannot control in-place quantization or recompute.
   - Qwen3-0.6B and Qwen3-1.7B configs (layers, KV heads, head dim, context, license).
   - vLLM's GPU support (V100 dropped? T4?), GPU rental prices, and the vLLM beginner-issue and PR-merge figures.
2. **Novelty.** Independently search for work that already does either unclaimed piece: (a) int4 CPU offload chosen per block alongside in-place quantization and recompute; (b) a cross-GPU map of where the best action flips. Prioritize Nov–Dec 2026 arXiv. Say whether `docs/novelty.md` missed anything, and close its "Not yet checked" list (MonoKV/MosaicKV, arXiv 2610.28637 and 2604.08426, SGLang HiCache, LMCache). Check the deciding quotes for the Stony Brook report and Allotrope against the PDFs.
3. **Feasibility.** Compute, don't estimate:
   - KV bytes per token for Qwen3-0.6B and 1.7B in FP16, int8 and int4, and how many tokens fit on a 24 GB 4090 and a 24 GB L4 after weights. At what context and concurrency does memory pressure start?
   - PCIe transfer time for one 16-token block at FP16 vs int4 (PCIe 4.0 x16), against the recompute cost of that block's tokens.
   - Whether the effect the policy needs (offload close to recompute on one GPU, clearly better or worse on another) is plausible at these model sizes. If not, say what model or setting would show it.
   - Whether the hour estimates per stage are realistic, compared with nano-vllm (about 1,200 lines) and similar projects.
4. **Technical risks.** Can Qwen3-0.6B run in fp32 on Apple MPS for the Hugging Face parity check? Does Triton support the int4 dequant path on Ada (4090, L4)? Anything in the plan that won't work as written.

## Boundaries

- **Always:** open every source you cite; label each finding as fact (sourced), inference or opinion; quote under 15 words per source.
- **Ask first:** anything that would cost money (rented GPUs) or install packages.
- **Never:** edit `docs/spec.md`, `src/t2s/model.py` or `src/t2s/train.py`; push to `main`. Proposed spec changes go in your report for Leo to decide.
- **Stop and ask** if a source contradicts the plan's core question (for example, a paper that already does both unclaimed pieces).

## Acceptance criteria

| Criterion | How it is checked |
| --- | --- |
| `notes/plan-validation.md` exists with sections Claims, Novelty, Feasibility, Risks, Proposed spec changes | `ls notes/plan-validation.md` and read the headings |
| Every row in the Claims table has a verdict and a URL you opened | Read the table: no empty verdict or source cells |
| The feasibility numbers come from a script, not prose | `uv run python scripts/kv_budget.py` prints the KV-per-token and tokens-that-fit tables |
| An overall verdict up top: proceed as planned / proceed with changes / rethink, in one paragraph | Read the first paragraph |
| Lint and tests still pass | `uv run ruff check . && uv run pytest` |

## Delivery

One PR titled "Plan validation", containing `notes/plan-validation.md` and `scripts/kv_budget.py`. The PR body gives the overall verdict, the three biggest corrections, and the commands with their output. Then stop. Leo decides which spec changes to make and brings the summary back to the planning chat.
