# Task 03: Apply the Plan Validation — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: use superpowers:executing-plans. Steps use checkbox syntax.

**Goal:** Make `docs/spec.md` and `docs/novelty.md` match `notes/plan-validation.md`, with a named drill for every stage.

**Architecture:** Documentation only. Two PRs from two worktrees, one per repo. I do the editing in this session; a fresh reviewer that hasn't seen the build then checks it.

**Spec:** `docs/tasks/03-apply-plan-validation.md`

## Context

PR #8 is merged, and its eleven proposed changes are not yet in the plan. Baseline today on `main`: `uv run ruff check .` passes, `uv run pytest` gives 26 passed. The greps for criteria 2, 4 and 11 currently find nothing, so they will show red, then green.

Plan mode is still on, so **nothing is committed yet**. On approval, the task spec becomes the first commit and this plan the second.

## Decisions I need you to confirm

Approving the plan accepts these. Anything not from the validation report is marked **mine**, and will be labelled that way in the PR body.

**1. Gate placement (from your earlier answer).** The gate runs right after stage 0, with standalone scripts. That still meets the task's "before stage 3". Reload cost is measured again inside the engine at the start of stage 3, because standalone numbers are a best case.

**2. Gate decision rule (mine).** Measured on Qwen3-0.6B, 4090 and L4, 3 repeats:

- **A, costs:** the break-even run length at position 0 (longest run that is faster to recompute than to reload in FP16) is at least 256 tokens on the 4090, **and** differs at least 2× between the 4090 and L4.
- **B, accuracy:** int4 costs at most 3 points on all 1,319 GSM8K questions. KL is reported but doesn't decide.

| Result | Decision |
| --- | --- |
| A and B pass | **Go:** stage 3 as written |
| Only B fails | **Change:** use int8 instead of int4, if int8 costs at most 1 point; otherwise stop |
| Only A fails | **Change:** keep the policy, but make the map about precision and link speed, with the H100 as the second GPU |
| Both fail | **Stop:** no policy. Publish the measured costs as a negative result; the hours go to engine and kernel |

`kv_budget.py` predicts about 3.5× at 5 ms of fixed cost and 2.6× at 50 ms, so A can fail but isn't rigged to. This replaces the "15% of cells" rule in my earlier draft: on these predictions, that rule would fail even in a good case.

**3. Hours.** Stage 3 at 45–50 h is **mine**: the report says 60–80 h with every baseline, or cut baselines.

| | Hours |
| --- | --- |
| Stage 0 | 10–15 |
| Gate | 3–5 |
| Stage 1 | 45–60 |
| Stage 2 | 20–25 |
| Stage 3, four baselines | 45–50 |
| Stage 4, spring: one upstream PR only | 5 (mine) |
| Posts | 20 |
| **Total** | **148–180** |

This uses the first item in the cut order: the vLLM port (10–15 h) moves to September. The high end leaves no slack and needs 10 h a week.

**4. Timeline (mine).**

| Window | Hours | Work |
| --- | --- | --- |
| Jan 15 – 30 | 13–20 | Stage 0, then the gate |
| Jan 31 – Mar 15 | 50–65 | Stage 1, upstream PR |
| Mar 16 – Apr 5 | 26–31 | Stage 2, post 1 |
| Apr 6 – May 11 | 45–50 | Stage 3 |
| May 12 – 21 | 14 | Posts 2 and 3 |

**5. Cut order (reordered, mine).** You chose to protect the measured study. New order: vLLM port (already used) → shared-prefix extension → H100 point → kernel tuning → int4 → second GPU class. The current order cuts the second GPU before int4 and kernel tuning. The "never cut" list stays.

**6. Split runs: the task has the direction backwards, I think.** Change 2 says "reload head, recompute tail". Early tokens are the cheap ones to recompute, and the report calls the head-load/tail-recompute direction "the less useful" one. I'd write: *consider recomputing the head while reloading the tail; vLLM's plugin allows only the reverse.*

**7. Two corrections outside the eleven.** The report also marked these spec lines wrong. I recommend fixing both:
- "T4 support is unconfirmed" → supported, but slow.
- "a survey names [speculative decoding × tiered KV] as unmeasured" → it names speculative decoding × *distributed* KV.

**8. Left out, for a separate task.** Research after PR #8 found that Downshift already mixes precisions per page in one kernel, and turned up more close work (PatchKV, 2610.21500, 2612.43473). It isn't in the validation report, so it isn't in scope. Until then, the spec will not call per-block mixing new.

## Global constraints

- Edit only `docs/spec.md`, `docs/novelty.md`, `notes/CURRENT.md`, and the reps guide in the other repo. This task's spec and plan files are also added, so criterion 9's diff will list them.
- Never edit `src/t2s/model.py`, `src/t2s/train.py` or `pyproject.toml`. Never push to `main`.
- No new close-out steps or throughput-log columns.
- Copy facts and figures from `notes/plan-validation.md`, with its source links.

## Review focus

1. A corrected claim survives elsewhere, such as A100 in a table, Weka in the protocol, or "six GPUs" in novelty.md.
2. Hours disagree between the stage table, timeline, cut order and text.
3. "Per block" wording remains where recompute now works per run.
4. The gate has an outcome that no rule covers.
5. An inference from the report gets written as a fact.

## Tasks

### Task 1: Branch and first commits

- [ ] Create worktree `.claude/worktrees/task-03` on branch `task-03-apply-plan-validation` from `origin/main`.
- [ ] Commit 1: `docs/tasks/03-apply-plan-validation.md`, unchanged.
- [ ] Commit 2: this plan, as `docs/tasks/03-apply-plan-validation-plan.md`.
- [ ] Run the baseline and save the "before" grep output for criteria 2, 3, 4, 6 and 11.

### Task 2: `docs/spec.md`

| Section | Edit | Change |
| --- | --- | --- |
| What is and isn't new | One-decision claim; AdaptCache and EvicPress first as closest work; Stony Brook "measured on two GPUs, simulated on six"; replace "Still to check" with FlexKV and the venue gaps | 3, 5 |
| Stages table and cut order | Gate row; new hours and stated total; decisions 3 and 5 | 1, 10 |
| Stage 0 | Four porting traps (head dim 128, q/k norm before RoPE, tied embeddings, `do_sample: true`); fp32 parity with CPU as the reference, then MPS; `transformers` added as a dev dependency during stage 0 | Also in PR 1 |
| New: go/no-go gate | What is measured, and the rule from decision 2 | 1 |
| Stage 1 | nano-vllm parity: block size 256 on both, near-greedy temperature, fixed output lengths, own latency harness | 10 |
| Stage 2 | Choose the int4 format first; start from vLLM's Triton int8/int4 kernels and use them as baselines | 6 |
| Stage 3 | Runs as the recompute unit; fixed cost and copy-out in the cost model; run length as main axis; split runs; four baselines; link speed as a controlled axis | 2, 3, 4, 10 |
| Stage 4 | What `OffloadingSpec` can and can't do; offload placement first; version chosen at port time; 42% / 59% merge figures | 7, 9 |
| Protocol | Synthetic multi-turn chat primary, no Weka at 32K, no-reuse control kept; PCIe state recorded under load | 8 |
| Budget | 4090 + L4, about 15 H100 hours ($40–66), no A100; total stays $150–350 | 4 |
| Timeline and risks | Decision 4, including a gate row; risk rows updated to match | 1, 10 |
| Workflow | New "How each stage is built" table below | Also in PR 1 |

**"How each stage is built"** (loop, ownership rule and experiment log stay as they are):

| Stage | Leo writes | Agents build | Drill | Check that proves it |
| --- | --- | --- | --- | --- |
| 0 | Model, training loop, weight loading | Parity test | Write the parity criteria before any code exists | The test passes for HF against itself and fails with one weight changed |
| Gate | Decision | Microbenchmark scripts | Split the benchmarks across agents; re-derive one number by hand | The hand-derived number is within 10% of the script's |
| 1 | Block manager, scheduler | Fuzz tests, trace replay, harness | (a) Plant a bug in the block manager. (b) List what could make the comparison unfair before accepting it | (a) The agent's tests fail with the bug and pass without it. (b) Every listed item is matched or disclosed next to the result |
| 2 | Kernel | Correctness fuzzing, microbenchmarks | Write the kernel yourself, get a fresh review, accept or reject each finding with a reason | Every finding has a written decision, and the fuzz tests pass |
| 3 | Cost model, policy, damage table | Sweep runner, plots | Set stop conditions, spend limit and checks before any long sweep | A dry run stops itself at a deliberately low limit |
| 4 | Policy port | Bench configs | Reproduce the upstream issue before asking an agent for a fix | The new test fails on upstream `main` and passes on the branch |

The stage 4 drill and the wording of the checks are mine.

- [ ] Edit section by section, in three commits: claim and stages; stage specs; protocol, budget, timeline and workflow.
- [ ] Check that hours agree: both totals are stated and both read 148–180.

### Task 3: `docs/novelty.md` and `notes/CURRENT.md`

- [ ] Rewrite the verdict and claim; fix the Downshift, Allotrope, ElasticKV, Penelope, Stint, ReKV and survey rows; add AdaptCache, EvicPress and the other missed papers.
- [ ] Delete the "Reversible precision" row.
- [ ] Replace "Not yet checked" with the report's closed table plus FlexKV, and update the "not yet independently verified" header.
- [ ] `CURRENT.md`: say the plan was updated from the validation. Keep the next step: bigram, then Rep 2.
- [ ] Commit.

### Task 4: Reps guide (ai-native-engineering)

- [ ] Worktree `~/projects/ai-native-engineering-task-03`, branch `reps-guide-stage-drills`, from `origin/main`.
- [ ] Row 5 (Verification): add the block-manager bug and the benchmark-fairness list. Row 7 (Long-horizon execution): add the sweep stop conditions.
- [ ] After line 249, add "After Rep 2": stage 0 starts Jan 15 with the same loop, one task per PR, and its first spec carries over the same-seed `generate` test.
- [ ] Commit. The guide says the Claude Doc is the live copy, so the PR body will note that it needs the same edit.

### Task 5: Review and PRs

- [ ] Run every acceptance command with plain `|` in the patterns; the `\|` in the task file is table escaping.
- [ ] A fresh reviewer subagent runs each criterion and checks each of the eleven changes against the report. Fix what it finds.
- [ ] Push both branches, open both PRs, run `/code-review` on each, and fix real findings.
- [ ] PR 1's body: the eleven-change table with section and line, each command with its output, and my additions labelled. Run `gh pr checks`, then stop.

**Criterion 3:** its grep covers `docs/`, so it will still match the task spec and this plan, which quote the old phrases. I'll show that output, plus a run limited to `docs/spec.md` and `docs/novelty.md` that prints nothing.

## Verification

- `uv run ruff check . && uv run pytest` passes, with 26 tests.
- All 12 acceptance commands run, with output in the PR bodies.
- `git diff --stat main` in each worktree lists only the files named above.
