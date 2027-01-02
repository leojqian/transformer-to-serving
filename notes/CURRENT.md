# Current state

**Where things stand:** Tasks 00 (scaffold), 01 (data and eval, PR #3), 02 (model tests, PR #15) and 03 (plan validation, PR #9) are done, so everything planned before stage 0 is finished. `t2s.data` loads Tiny Shakespeare (char vocab of 65, 90/10 split, `get_batch`) and `t2s.eval.estimate_loss` gives a repeatable loss on fixed seeded batches. The bigram model and training loop (PR #13) train to a loss of about 2.48 on train and val. Claude wrote that code at Leo's request.

**Plan changed on 12-31:** the project was re-scoped (see `docs/spec.md`). The old stage 1 is now a capped stage 0: bigram → small GPT in the Qwen3 architecture → load Qwen3-0.6B weights and match Hugging Face. The centerpiece is a five-action KV policy (stage 3). Speculative decoding is cut.

**Task 03 done on 01-01 (PR #9):** `docs/spec.md` and `docs/novelty.md` now match the validation (`notes/plan-validation.md`): a narrower novelty claim, a go/no-go gate right after stage 0, and a drill for each stage. The throughput log is stopped.

**Open before the gate runs:**
- Decide whether to fix the gate rule. Its 2× test can fail just because of which published L4 speed is right (numbers and a suggested fix are in PR #9).
- Task not yet written: add the later prior work to the docs (Downshift already mixes precisions per page; PatchKV, 2610.21500, 2612.43473).

**No guide yet** for stage 0 or later. The stage 0 guide goes in `ai-native-engineering/tracks/C-ml-systems/` and is needed by Jan 15.

**Task 02 done on 01-02 (PR #15):** `tests/test_model.py` checks `forward` and `generate`, and caught all 12 planted bugs. The small GPT should pass the same tests: change the `model` fixture and its import. `train.py` has no tests; running it is the check. CI skips the five `mps` tests, so run `uv run pytest` on the Mac too.

**Known issue:** an Intel build of Python 3.11 (installed through `uv` on 01-01) gets picked up by new worktrees, and `torch` then won't install. Fix: `uv python uninstall cpython-3.11.18-macos-x86_64-none`, or set `UV_PYTHON` to the arm64 Python.

**Next step:** stage 0, from Jan 15: the small GPT in the Qwen3 architecture, starting with its spec and the stage 0 guide. The Meta round on Jan 14 comes first.
