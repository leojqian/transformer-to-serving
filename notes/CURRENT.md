# Current state

**Where things stand:** Task 00 (repo scaffold) is in place. Task 01 (data and eval) is in review: `t2s.data` (Tiny Shakespeare, char vocab, 90/10 split, `get_batch`) and `t2s.eval.estimate_loss`, with tests for every acceptance criterion. There is no model or training code yet.

**Next step:** Leo writes the bigram model in `src/t2s/model.py` against the model contract in `docs/tasks/01-data-and-eval.md`. Then Rep 2: tests against that model.
