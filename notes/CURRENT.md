# Current state

**Where things stand:** Tasks 00 (scaffold) and 01 (data and eval, PR #3, merged 12-29) are done. `t2s.data` loads Tiny Shakespeare (char vocab of 65, 90/10 split, `get_batch`) and `t2s.eval.estimate_loss` gives a repeatable loss on fixed seeded batches. There is no model or training code yet.

**Next step:** Leo writes the bigram model in `src/t2s/model.py` against the model contract in `docs/tasks/01-data-and-eval.md` (logits only, shape `(B, T, vocab_size)`). Then Rep 2: tests against that model.
