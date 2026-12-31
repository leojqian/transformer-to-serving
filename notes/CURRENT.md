# Current state

**Where things stand:** Tasks 00 (scaffold) and 01 (data and eval, PR #3, merged 12-29) are done. `t2s.data` loads Tiny Shakespeare (char vocab of 65, 90/10 split, `get_batch`) and `t2s.eval.estimate_loss` gives a repeatable loss on fixed seeded batches. There is no model or training code yet.

**Plan changed on 12-31:** the project was re-scoped (see `docs/spec.md`). The old stage 1 is now a capped stage 0: bigram → small GPT in the Qwen3 architecture → load Qwen3-0.6B weights and match Hugging Face. The centerpiece is a five-action KV policy (stage 3). Speculative decoding is cut.

**Next step:** Leo writes the bigram model in `src/t2s/model.py` against the model contract in `docs/tasks/01-data-and-eval.md` (logits only, shape `(B, T, vocab_size)`). Then Rep 2: tests against that model. The Meta round on Jan 14 comes first; stage 0 proper starts Jan 15.
