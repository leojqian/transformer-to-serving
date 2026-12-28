# Task 00: repo scaffold

## Goal
A working project skeleton for Transformer-to-Serving, with checks, so later tasks have tests, lint and CI from day one. No model code.

## Deliverables
- AGENTS.md (under 100 lines): project goal (one paragraph, from docs/spec.md), repo layout, run commands, ownership rules, delivery rules. CLAUDE.md containing only @AGENTS.md.
- Layout: src/t2s/ (package), tests/, bench/, docs/design/, docs/tasks/, notes/learning/, results/
- pyproject.toml: Python 3.11+, deps torch, numpy, tiktoken; dev deps pytest, ruff
- notes/throughput-log.md with columns: Date | Task | Spec min | My active min | Agent min | Passed first try? | Defects caught in review | Defects found later | Rule added
- notes/CURRENT.md (where things stand, next step) and results/runs.tsv (header row only)
- GitHub Actions CI running ruff check and pytest
- A Claude Code PreToolUse hook in .claude/settings.json that blocks Edit/Write on src/t2s/model.py and src/t2s/train.py, with a message saying these files are mine

## Ownership rules (put in AGENTS.md)
- I write src/t2s/model.py and src/t2s/train.py, and later the KV cache, scheduler and kernel. Agents never edit them; they write tests against them.
- docs/spec.md wins on any conflict.
- Shared knowledge: ~/projects/knowledge/INDEX.md. Read the relevant file before research or design work.

## Acceptance criteria
- pytest passes, with one smoke test that imports t2s
- ruff check . passes
- CI passes on the PR
- An attempt to write src/t2s/model.py is blocked by the hook, shown in the PR description
- AGENTS.md is under 100 lines

## Constraints
No model, training or data code. Don't create model.py or train.py; I will.

## Out of scope
Data loading, benchmarks, Modal setup.

## Stop and ask if
A dependency choice isn't clear, or the hook can't be tested.
