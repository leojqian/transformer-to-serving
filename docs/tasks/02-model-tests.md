# Task 02: model tests

Jan 2, 2027 · Spec drafted by Claude, approved by Leo · Owner: agent · Depends on: PR #13 (bigram model)

## Goal

Tests that catch real bugs in `src/t2s/model.py`, and that the stage 0 GPT can reuse unchanged except for how the model is built.

## Deliverables

- `tests/test_model.py`. No other code changes and no new dependencies.

## Behavior to protect

**`model(x)`**
- Takes `int64` ids of shape `(B, T)` and returns one tensor of logits, shape `(B, T, vocab_size)`: no loss and no tuple.
- The logits at position `t` don't depend on tokens after `t`.
- An untrained model starts near a uniform guess, and can learn a simple pattern.

**`generate(idx, max_new_tokens, generator=None)`**
- Returns the prompt unchanged, followed by exactly `max_new_tokens` new ids, all in the vocabulary. With `max_new_tokens=0` it returns the prompt.
- Draws each token from the softmax of the logits at the **last** position, given everything generated so far.
- Samples; it doesn't always take the most likely token.
- All randomness comes from `generator` when one is passed. PyTorch's global random state is then neither read nor changed.
- Tracks no gradients.

**Both** run on the device the model is on.

## Acceptance criteria

Criteria 1–10 run as `uv run pytest tests/test_model.py -k <name>`.

| # | Criterion | `<name>` |
| --- | --- | --- |
| 1 | For `(B, T)` of `(1, 1)` and `(4, 8)`, `model(x)` is a `torch.Tensor` of shape `(B, T, 65)` with a floating dtype | `logits_shape` |
| 2 | Changing every token after position `t` leaves the logits at positions `0..t` the same within 1e-5, for every `t` in an 8-token input | `no_future_leak` |
| 3 | The untrained loss on seeded random tokens (`B=32`, `T=32`, 65 ids) is between 4.0 and 5.0 | `initial_loss` |
| 4 | On one fixed batch where each next id is the current id plus one, 500 AdamW steps at `lr=1e-2` bring the loss to at most 10% of its starting value | `learns_fixed_batch` |
| 5 | For a `(2, 3)` prompt and `max_new_tokens` of 0, 1 and 20: the output shape is `(2, 3 + n)`, the first 3 columns equal the prompt, and every id is from 0 to 64 | `generate_shape` |
| 6 | With `forward` replaced by a stub that puts nearly all probability on "current id plus one" at each position, a `(2, 3)` prompt whose first and last ids differ continues by counting up from each row's **last** id for 10 tokens | `generate_last_position` |
| 7 | With a stub that always gives probabilities 0.2, 0.3 and 0.5, one new token for each of 5,000 rows matches each probability within 0.05 | `generate_samples` |
| 8 | The same generator seed gives identical ids whatever the global seed is; a different generator seed gives different ids; the global random state is the same before and after | `generate_seeded` |
| 9 | Gradients are disabled every time `generate` calls `forward`, and are enabled again afterwards | `generate_no_grad` |
| 10 | With a stub whose next id is the sum of all ids so far (mod 65), a 3-token prompt continues with the right running sums for 5 tokens, so every step sees the whole sequence | `generate_full_context` |
| 11 | Criteria 1 and 5 also hold on `mps`, with the output on the model's device; skipped where `mps` isn't available | `uv run pytest tests/test_model.py -k mps -rs` shows passes, not skips, on Leo's Mac |
| 12 | The file's tests finish in under 30 seconds and need no network | `time uv run pytest tests/test_model.py -m "not network"`, with no `network` marker in the file |
| 13 | Each planted bug below makes at least one test fail, and the unmodified model passes | `uv run pytest tests/test_model.py` once per bug, results in a table in the PR body |
| 14 | The full suite and lint pass, locally and in CI | `uv run ruff check . && uv run pytest`, then `gh pr checks` |
| 15 | Only the spec, the tests and `notes/CURRENT.md` changed | `git diff --name-only origin/main...HEAD` |

Measured on the current model before writing this, so the limits have room: the untrained loss was 4.58–4.76 over 200 seeds, criterion 4 reached at most 3.6% over 10 seeds, and the largest gap for criterion 7 was 0.017 over 50 seeds.

## Planted bugs (criterion 13)

The coordinator plants these one at a time in a throwaway worktree, after the tests are written. The agent writing the tests isn't shown this list.

| Bug | Should be caught by |
| --- | --- |
| `generate` uses the first position's logits | 6 |
| Softmax over the batch dimension | 6 |
| `generate` keeps predicting from the original prompt, not the growing sequence | 6 |
| `generate` passes only the newest token to `forward` | 10 |
| Argmax instead of sampling | 7 |
| The generator is ignored | 8 |
| `generate` returns only the new tokens | 5 |
| `torch.no_grad()` removed | 9 |
| `forward` returns `(logits, None)` | 1 |
| `forward` mixes in the next token | 2 |
| Embedding weights 10 times too large | 3 |
| `forward` detaches the logits, so nothing trains | 4 |

If a bug survives, fix the test, not the list.

Criterion 10 and its bug were added during the build: the test writer pointed out that "given everything generated so far" had no criterion.

## Constraints

- Don't edit `src/t2s/`. If a test fails because of a bug in the model, stop and report it; never weaken a test to make it pass.
- Build the model in one helper or fixture, so the GPT only needs that changed. Don't touch `token_table` or count parameters: both are bigram-only.
- Use small seeded tensors, not Tiny Shakespeare. Tests compute the loss themselves with `F.cross_entropy`.

## Out of scope

- `train.py`: its loop sits inside `main()`, so it is checked by running it, not by these tests.
- Cropping to `block_size`, temperature, top-k and greedy options, and switching to eval mode in `generate`: the bigram has none of them. They belong to the stage 0 specs.

## How to run it

1. Leo approves this spec. The criteria table serves as the plan, so there is no separate plan file.
2. A fresh agent writes the tests from a copy of this spec without the "Planted bugs" section.
3. The coordinator plants the bugs, then runs `/code-review`.
4. One PR, including the `notes/CURRENT.md` update. Leo merges.

## Stop and ask if

- A criterion can't be tested without changing `model.py`.
- The current model fails any criterion.
