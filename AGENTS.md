# Transformer-to-Serving

## Goal

Train a small GPT-style transformer from scratch, then build the system that serves it: a paged KV cache, a custom Triton attention kernel, and quantized, tiered KV memory. The work has four stages (train, inference engine, Triton kernel, quantized and tiered KV), and each one ships a working, benchmarked result on its own. The full plan is in `docs/spec.md`.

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
| `notes/throughput-log.md` | One row per task: time spent and defects |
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

- Leo writes `src/t2s/model.py` and `src/t2s/train.py`, and later the KV cache, scheduler and kernel. Agents never edit them, by any tool or shell command; they write tests against them. A hook in `.claude/settings.json` blocks Edit and Write on `model.py` and `train.py`.
- `docs/spec.md` wins on any conflict.
- Shared knowledge: `~/projects/knowledge/INDEX.md`. Read the relevant file before research or design work.

## Delivery

- Deliver every change on a branch with a pull request, then stop. Leo merges.
- Never merge a pull request or push to `main` unless Leo says so.
- Report a check as passed only if it ran in this session, and name the command.
- The PR body shows the commands run and their output: red then green for new tests, plus each acceptance criterion's check.
