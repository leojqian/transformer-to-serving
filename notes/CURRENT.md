# Current state

**Where things stand:** Tasks 00 (scaffold) and 01 (data and eval, PR #3, merged 12-29) are done. `t2s.data` loads Tiny Shakespeare (char vocab of 65, 90/10 split, `get_batch`) and `t2s.eval.estimate_loss` gives a repeatable loss on fixed seeded batches. There is no model or training code yet.

**Plan changed on 12-31:** the project was re-scoped (see `docs/spec.md`). The old stage 1 is now a capped stage 0: bigram → small GPT in the Qwen3 architecture → load Qwen3-0.6B weights and match Hugging Face. The centerpiece is a five-action KV policy (stage 3). Speculative decoding is cut.

**Task 03 done on 01-01 (PR #9):** `docs/spec.md` and `docs/novelty.md` now match the validation (`notes/plan-validation.md`): a narrower novelty claim, a go/no-go gate right after stage 0, and a drill for each stage. The throughput log is stopped.

**Open before the gate runs:**
- Decide whether to fix the gate rule. Its 2× test can fail just because of which published L4 speed is right (numbers and a suggested fix are in PR #9).
- Task not yet written: add the later prior work to the docs (Downshift already mixes precisions per page; PatchKV, 2610.21500, 2612.43473).

**No guide yet** for stage 0 or later. The stage 0 guide goes in `ai-native-engineering/tracks/C-ml-systems/` and is needed by Jan 15.

**Next step:** Leo writes the bigram model in `src/t2s/model.py` against the model contract in `docs/tasks/01-data-and-eval.md` (logits only, shape `(B, T, vocab_size)`). Then Rep 2: tests against that model. The Meta round on Jan 14 comes first; stage 0 proper starts Jan 15.
