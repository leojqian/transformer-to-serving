# Task 01: data and eval

## Goal
Character-level Tiny Shakespeare, batched for training, plus a repeatable loss estimate, so Leo can debug the stage 1 model and training loop against numbers he trusts. An agent builds this while Leo writes the bigram model in `src/t2s/model.py`.

## Deliverables
- `src/t2s/data.py`: download, vocabulary, split, `get_batch`
- `src/t2s/eval.py`: `estimate_loss`
- `tests/test_data.py`, `tests/test_eval.py`
- `pyproject.toml`: register a `network` pytest marker. No new dependencies.

## Model contract
What `model.py` must satisfy for `estimate_loss` to work:
- `model` is a `torch.nn.Module` with at least one parameter.
- `model(x)` takes `int64` token ids of shape `(B, T)` and returns only logits, of shape `(B, T, vocab_size)`. It takes no targets and returns no loss.

Tests use small stub models that follow this contract. They never import `t2s.model`.

## Behavior

### Data (`t2s.data`)

`load() -> CharData`
- Source, pinned to a commit: `https://raw.githubusercontent.com/karpathy/char-rnn/370cbcd448eb7daf32f21a6be560b70e0b33c4e3/data/tinyshakespeare/input.txt`
- SHA-256: `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`
- Local copy: `data/tinyshakespeare.txt` under the repo root, whatever the current directory. `data/` is already gitignored.
- If the local copy is missing, download it, check the hash, then move it into place, so a failed download never leaves a file there.
- If the local copy exists, check its hash and don't use the network. On a mismatch, raise `ValueError` naming the path; don't overwrite the file.
- Cache the result in memory, so repeated `get_batch` calls don't reread the file.
- Importing the module does no file or network access.

`build(text) -> CharData`
- Pure function that `load` calls on the file's text. Tests use it with inline text.
- Vocabulary: the sorted unique characters of the whole text.
- Split: the first `int(0.9 * len(text))` characters are train and the rest are val. No shuffling.

`CharData` holds `train` and `val` (1-D `int64` CPU tensors) and `vocab_size`, with `encode(str) -> list[int]` and `decode(list[int]) -> str`.

`get_batch(split, batch_size, block_size, device="cpu", generator=None) -> (x, y)`
- `split` is `"train"` or `"val"`; anything else raises `ValueError`.
- `x` and `y` are `int64`, shape `(batch_size, block_size)`, on `device`. `y` is `x` shifted one character ahead in the text.
- Start positions are uniform, with replacement, over every position that leaves room for `block_size + 1` characters.
- Raises `ValueError` if the split has fewer than `block_size + 1` characters.
- Positions are drawn on the CPU from `generator`, or from PyTorch's global generator if it is `None`. A given seed therefore picks the same batches on CPU, MPS and CUDA.

### Eval (`t2s.eval`)

`estimate_loss(model, iters, batch_size, block_size) -> {"train": float, "val": float}`
- Each value is the mean, over `iters` batches, of the cross-entropy (in nats) averaged over every position in the batch.
- Each split gets its own new CPU generator with a fixed seed (1337), so every call with the same arguments scores the same batches.
- Never reads or advances PyTorch's global random state.
- Runs in eval mode without gradients, then restores the model's previous train/eval mode, even if the model raises.
- Uses the device of the model's first parameter.
- Raises `ValueError` if `iters < 1`.

## Acceptance criteria

| # | Criterion | Check |
| --- | --- | --- |
| 1 | The real dataset has 1,115,394 characters, `vocab_size` 65, 1,003,854 train tokens and 111,540 val tokens | `uv run pytest tests/test_data.py -k real_dataset` |
| 2 | `decode(encode(s)) == s`, and train followed by val decodes to the original text | `uv run pytest tests/test_data.py -k roundtrip` |
| 3 | A present, valid file is loaded without network; a corrupted file raises `ValueError` and is left unchanged; a download with the wrong hash leaves no file at the final path | `uv run pytest tests/test_data.py -k download` |
| 4 | `get_batch` returns the right shapes and dtype; each `x` row is a contiguous slice of the requested split, and its `y` row is the same slice one character later | `uv run pytest tests/test_data.py -k batch_contents` |
| 5 | On a tiny split, the first and last valid start positions both get drawn; a split of exactly `block_size + 1` characters works, and one character fewer raises `ValueError` | `uv run pytest tests/test_data.py -k batch_bounds` |
| 6 | Generators with the same seed give identical batches; an unknown split raises `ValueError` | `uv run pytest tests/test_data.py -k batch_args` |
| 7 | A stub that returns all-zero logits scores `ln(vocab_size)` on both splits, within 1e-5 (4.1744 for the real vocabulary) | `uv run pytest tests/test_eval.py -k uniform` |
| 8 | With a stub whose loss differs by batch, the result equals a separately computed mean over the same seeded batches, within 1e-5 | `uv run pytest tests/test_eval.py -k mean` |
| 9 | Two calls on an unchanged model return exactly equal results on CPU, and the global random state is the same before and after | `uv run pytest tests/test_eval.py -k repeatable` |
| 10 | The model sees eval mode and disabled gradients during the call; its previous mode is restored, whether it was train or eval, and also after an exception | `uv run pytest tests/test_eval.py -k mode` |
| 11 | All tests except the real-dataset one pass without network | `uv run pytest -m "not network"` |
| 12 | The full suite and lint pass locally | `uv run pytest && uv run ruff check .` |
| 13 | CI passes on the PR, including the real-dataset test | `gh pr checks` |

Only the test for criterion 1 carries the `network` marker. It runs by default. The tests for criterion 3 fake the download.

## Constraints
- Don't create or edit `src/t2s/model.py` or `src/t2s/train.py`.
- Write the minimum: no config objects, dataset registry or tokenizer class hierarchy.

## Out of scope
TinyStories, BPE and tiktoken; the model, training loop and checkpoints; text generation; logging to `results/runs.tsv`; data loader workers and pinned memory.

## Approaches considered

| Decision | Chosen by Leo | Alternatives |
| --- | --- | --- |
| Model output | Logits only: keeps the model to architecture, and stage 2 needs only logits | `(logits, loss)`: one shared loss definition, but mixes training into the model |
| Eval sizes | Explicit arguments: nothing hidden | A bound batch function: more indirection. Module constants: can disagree with the model |
| Eval batches | Fixed seed: changes in loss come from the model. Accepts a small constant sampling bias | Fresh batches: noisier, and evaluating shifts the training random sequence |
| Getting the data | Download on first use, with a hash check | Commit the file: breaks the no-data-in-git rule. Separate script: an extra step per machine |

Calls made in this spec, not discussed with Leo: the 90/10 split in text order, module-level cached data behind `get_batch`, seed 1337, raising on a corrupted local file, and the file layout.

## Stop and ask if
- The pinned URL is unavailable or its hash doesn't match.
- The model contract above conflicts with what Leo has written in `model.py`.
