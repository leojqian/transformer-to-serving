# Task 03: apply the plan validation

Dec 31, 2026 · Owner: agent (docs only) · Depends on: the plan-validation PR merged to `main`

## Goal

Update the plan so it reflects `notes/plan-validation.md`, and keep the AI-native practices built into it: every stage still runs through the loop, and every stage has a named drill. Two PRs, one per repo.

## Scope

**PR 1, transformer-to-serving** (`docs/spec.md`, `docs/novelty.md`, `notes/CURRENT.md`, `AGENTS.md`). Apply all eleven "Proposed spec changes" in `notes/plan-validation.md`, numbered as there:

1. A go/no-go gate before stage 3: 3–5 h of microbenchmarks (fixed cost and time of reload and recompute by run length; int4 KL and GSM8K damage on Qwen3-0.6B), with the threshold that decides go, change or stop written into the spec.
2. Recompute unit is a contiguous run of blocks; the cost model gains a fixed cost per action and the copy-out; run length is the map's main axis; split runs (reload head, recompute tail) considered.
3. Narrow the claim to the one-decision wording in the validation's Novelty section; add AdaptCache and EvicPress as closest prior work and an AdaptCache-style utility as a baseline; drop "reversible precision".
4. GPUs: 4090 + L4 base pair, H100 third point, no A100; link speed as a controlled axis; budget updated.
5. "Measured on two GPUs, simulated on six" for the Stony Brook report.
6. Stage 2 starts from vLLM's Triton int8/int4 kernels (also baselines); the int4 format decision (with or without rotation) comes first.
7. Stage 4: what a custom `OffloadingSpec` can and can't do; port offload placement first; vLLM version chosen when the port starts.
8. Synthetic multi-turn chat is the primary workload; drop the Weka trace at 32K.
9. Upstream figures: 42% of opened PRs merge, 59% of decided ones.
10. Hours: stage 1 45–60 h with nano-vllm parity defined by matched block size and sampling; stage 3 cut to four baselines (vLLM recompute, vLLM offload, quantize-only ladder, AdaptCache-style utility). Recompute the totals and update the timeline and cut order so they fit 145–180 h before summer.
11. `docs/novelty.md`: fix the rows the validation marked wrong; replace "Not yet checked" with its closed table plus FlexKV.

Also in PR 1:

- Add the porting traps and the MPS fp32 parity finding (CPU as reference) to stage 0, and `transformers` as a dev dependency to add in stage 0 (don't add it now).
- Add a **"How each stage is built"** subsection to the spec's Workflow section: a table with one row per stage (0, gate, 1, 2, 3, 4) and columns *Leo writes*, *Agents build*, *Drill*, *Check that proves it*. Drills to include: spec-first parity criteria (stage 0); split the gate's microbenchmarks across agents and re-derive one number by hand (gate); plant a bug in the block manager and confirm the agent's tests catch it (stage 1); list what could make a benchmark comparison unfair before accepting it (stage 1); write the kernel yourself, get a fresh review, accept or reject each finding with a reason (stage 2); set stop conditions, spend limit and checks before any long sweep (stage 3).
- Keep the Workflow section's loop (spec with a command per criterion → plan → agent build → fresh review → close-out), the ownership rule and the experiment log. Don't add required steps to the close-out.
- `notes/CURRENT.md`: note that the plan was updated from the validation; next step unchanged (bigram, then Rep 2).
- `AGENTS.md`: replace the Goal section's old four-stage summary with the re-scoped one (the KV question, stages 0–4, a pointer to `docs/spec.md`), and add the cost model and policy to the Ownership list of what Leo writes. Change nothing else in it.

**PR 2, ai-native-engineering** (`tracks/A-execution/first-reps-transformer-to-serving.md` only). In the "Applying all eight competencies" table, add the new drills (block-manager bug, benchmark fairness, sweep stop conditions) to the matching competency rows (5 Verification, 5 or 1 as fits, 7 Long-horizon execution), and add an "After Rep 2" paragraph: stage 0 starts Jan 15 with the same loop, one task per PR, and its first spec carries over the same-seed `generate` test.

## Acceptance criteria

| # | Criterion | Check |
| --- | --- | --- |
| 1 | Every one of the eleven changes is applied | A table in the PR body maps each number to the spec section and line it changed; the reviewer subagent confirms each row |
| 2 | The go/no-go gate states its decision rule in numbers | `grep -n -i "go/no-go" docs/spec.md` shows the gate, and its row in the timeline |
| 3 | Known-wrong claims are gone | `grep -rn -E "six GPUs\|already measured on six\|[Rr]eversible precision" docs/` prints nothing (except inside a sentence correcting it) |
| 4 | New prior work is cited | `grep -c -E "AdaptCache\|EvicPress" docs/spec.md docs/novelty.md` is at least 1 in each file |
| 5 | Stage hours, timeline and cut order agree | The stage table's total and the timeline's total are stated, and both are within 145–180 h or the spec says which cut brings them there |
| 6 | "How each stage is built" exists with a row per stage and a drill and check in every row | `grep -n "How each stage is built" docs/spec.md`; read the table: no empty cell |
| 7 | The loop, ownership rule and experiment log are still in Workflow | `grep -n -E "ownership\|experiment log\|fresh review" -i docs/spec.md` |
| 8 | Reps guide drills and "After Rep 2" added | `grep -n -E "After Rep 2\|block manager\|stop condition" tracks/A-execution/first-reps-transformer-to-serving.md` (in ai-native-engineering) |
| 9 | Nothing outside scope changed | `git diff --stat main` in each repo lists only the files named in Scope |
| 10 | Baseline still green | `uv run ruff check . && uv run pytest` |
| 11 | Stage 0 has the porting traps and the CPU-reference parity rule | `grep -n -i -E "head dim\|tied\|CPU as (the )?reference" docs/spec.md` |
| 12 | CURRENT.md notes the update and keeps the next step | `grep -n -i -E "validation\|bigram" notes/CURRENT.md` |
| 13 | AGENTS.md matches the re-scope | `grep -n -i -E "stage 0\|cost model" AGENTS.md` shows both; `grep -n "four stages" AGENTS.md` prints nothing |

## Boundaries

- **Always:** work in a worktree on a branch from `main`; label anything you add that isn't from the validation report as your own suggestion in the PR body, not in the docs.
- **Ask first:** any change not listed in Scope; any of the eleven you think is wrong (say why and leave it out rather than changing it).
- **Never:** edit `src/t2s/model.py`, `src/t2s/train.py` or `pyproject.toml`; push to `main`; add required steps to the close-out or columns to the throughput log.

## Stop and ask if

- The hours can't be brought within 145–180 h without cutting something outside the fixed cut order.
- A validation finding contradicts another one.

## How to run it (the loop)

1. Plan with Superpowers writing-plans into `docs/tasks/03-apply-plan-validation-plan.md`, then **stop for Leo's approval** before editing.
2. Build in a worktree; commit in small steps.
3. Before opening the PRs, run a **fresh reviewer subagent** that has not seen the build: it checks each acceptance criterion by running its command, and each of the eleven changes against `notes/plan-validation.md`. Fix what it finds.
4. Open the two PRs. Each PR body shows every check command with its output, and PR 1 includes the eleven-change table. Then stop; Leo merges and does the close-out.
