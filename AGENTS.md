# Transformer-to-Serving

## Goal

Answer one measured question: on a given GPU, should a KV-cache block stay in FP16, be quantized in place, be offloaded to CPU (FP16 or int4), or be dropped and recomputed? The work runs in stages 0–4: stage 0 writes a small GPT in the Qwen3 architecture and loads Qwen3-0.6B, stage 1 builds the serving engine, stage 2 the mixed-precision Triton kernel, stage 3 the cost model and policy, and stage 4 the vLLM work. A go/no-go gate after stage 0 decides whether the policy gets built. The full plan is in `docs/spec.md`.

## Layout

| Path | Holds |
| --- | --- |
| `src/t2s/` | The package |
| `tests/` | pytest tests |
| `bench/` | Benchmarks |
| `docs/spec.md` | Project spec |
| `docs/design/` | One short design doc per stage component, written before code |
| `docs/tasks/` | Task specs |
| `notes/CURRENT.md` | Where things stand and the next step |
| `notes/throughput-log.md` | Per-task log, stopped Jan 1, 2027; kept as history |
| `notes/learning/` | Learning notes |
| `results/runs.tsv` | One line per experiment run |

## Commands

```bash
uv sync                # install, including dev tools
uv run pytest          # tests
uv run ruff check .    # lint
```

CI runs the same lint and tests on every pull request.

Start each session by reading `notes/CURRENT.md` and running these checks. If the baseline is red, fix it before new work.

## Task specs

- One spec per task, in `docs/tasks/NN-<name>.md`. When Superpowers brainstorming writes a spec, save it there, not in `docs/superpowers/specs/`. Plans from writing-plans go next to it as `docs/tasks/NN-<name>-plan.md`.
- Every acceptance criterion names the command that checks it.

## Ownership

- Leo writes `src/t2s/model.py` and `src/t2s/train.py`, and later the KV cache, scheduler, kernel, cost model and policy. Agents never edit them, by any tool or shell command; they write tests against them. A hook in `.claude/settings.json` blocks Edit and Write on `model.py` and `train.py`.
- `docs/spec.md` wins on any conflict.
- Shared knowledge: `~/projects/knowledge/INDEX.md`. Read the relevant file before research or design work.

## Delivery

- Deliver every change on a branch with a pull request, then stop. Leo merges.
- Never merge a pull request or push to `main` unless Leo says so.
- Report a check as passed only if it ran in this session, and name the command.
- The PR body shows the commands run and their output: red then green for new tests, plus each acceptance criterion's check.
