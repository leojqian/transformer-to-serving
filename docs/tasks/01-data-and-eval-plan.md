# Plan: Task 01, data and eval

## Context
`docs/tasks/01-data-and-eval.md` asks for character-level Tiny Shakespeare (`src/t2s/data.py`) and a repeatable loss estimate (`src/t2s/eval.py`), so Leo can debug the bigram model he is writing in `model.py` against numbers he trusts. Nothing exists yet besides `src/t2s/__init__.py` and a smoke test. Tests come first (TDD), then the code. `model.py` / `train.py` are not touched; tests use stub models only.

## Setup
1. Branch `task-01-data-and-eval` off `main` (in this checkout; no concurrent session).
2. First commit carries the uncommitted docs already in the tree: `docs/tasks/01-data-and-eval.md`, the `AGENTS.md` and `notes/CURRENT.md` edits. Save this plan as `docs/tasks/01-data-and-eval-plan.md` (per AGENTS.md).
3. `pyproject.toml`: add `[tool.pytest.ini_options] markers = ["network: needs internet access"]`. No new dependencies (download uses `urllib.request`, hashing `hashlib`).

## Design choices the tests rely on
- `DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "tinyshakespeare.txt"`, `URL`, `SHA256` are module constants; `_fetch(url) -> bytes` is the only network call. Tests monkeypatch these three/four names.
- `load()` is wrapped in `functools.cache`; `get_batch` calls `load()` by global name at call time, so tests monkeypatch `t2s.data.load` to return a `build(...)` of tiny text. A `clear_cache` fixture calls `load.cache_clear()`.
- `eval.py` does `from t2s import data` and calls `data.get_batch(...)`, so the same monkeypatch keeps eval tests offline.
- Test text trick: `"".join(chr(0x4E00 + i) for i in range(n))` has distinct, already-sorted chars, so token id == position in the text. A row is a contiguous slice iff `x[r] == arange(x[r,0], x[r,0]+T)`, and `y == x + 1`.

## Tests first (all red before any implementation)

### `tests/test_data.py`
| Test | Proves | AC |
| --- | --- | --- |
| `test_real_dataset` (`@pytest.mark.network`) | Real `load()` downloads/verifies the pinned file: 1,115,394 chars, vocab 65, train 1,003,854, val 111,540 | 1 |
| `test_roundtrip_encode_decode` | `decode(encode(s)) == s` on inline text with mixed chars/newlines | 2 |
| `test_roundtrip_split_concat` | `decode(train + val) == text`, and `len(train) == int(0.9*len(text))` (split in text order, no shuffle); vocab is sorted unique chars | 2 |
| `test_download_uses_valid_local_file` | Present file with matching hash loads; `_fetch` patched to raise, so no network is touched | 3 |
| `test_download_corrupt_local_file_raises` | Mismatched hash → `ValueError` whose message contains the path; file bytes unchanged; `_fetch` not called | 3 |
| `test_download_bad_hash_leaves_no_file` | Missing file + fake `_fetch` returning wrong bytes → `ValueError`; final path absent; no temp file left in the dir | 3 |
| `test_download_good_writes_file` | Missing file + fake `_fetch` returning correct bytes → file written, `load()` works; second call hits the cache (`_fetch` called once) | 3 |
| `test_batch_contents` | For both splits: shape `(B, T)`, dtype `int64`, device cpu; each `x` row is a contiguous slice of that split (val ids offset by `len(train)`); `y == x + 1` | 4 |
| `test_batch_bounds_extremes_drawn` | Split of length `T+3` (3 valid starts), big batch with seeded gen → set of starts == `{0,1,2}` (first and last both drawn, nothing beyond) | 5 |
| `test_batch_bounds_exact_and_too_short` | Split of exactly `T+1` works (start always 0); `T+2` block on the same split raises `ValueError` | 5 |
| `test_batch_args_seeded_generators_match` | Two `torch.Generator().manual_seed(s)` give identical `(x, y)`; `generator=None` after `torch.manual_seed(s)` twice also matches | 6 |
| `test_batch_args_unknown_split` | `split="test"` raises `ValueError` | 6 |

### `tests/test_eval.py`
Stubs (tiny `nn.Module`s following the model contract; data patched to tiny built text):
- `ZeroLogits`: one dummy parameter, returns `zeros(B, T, V)`.
- `TokenDependent`: fixed-seed `nn.Embedding(V, V)`, so loss differs by batch.
- `Recorder`: records `self.training` and `torch.is_grad_enabled()` in `forward`; optional `raise_`.

| Test | Proves | AC |
| --- | --- | --- |
| `test_uniform_zero_logits` | Both splits score `ln(V)` within 1e-5 | 7 |
| `test_mean_matches_manual` | Result equals manual loop: fresh `Generator().manual_seed(1337)` per split, `iters` `get_batch` calls, `F.cross_entropy` on flattened logits, mean — within 1e-5 | 8 |
| `test_repeatable_and_global_rng_untouched` | Two calls exactly equal; `torch.get_rng_state()` identical before/after | 9 |
| `test_mode_eval_and_no_grad_restores_train` | Forward saw `training=False`, grad disabled; model back in train mode after | 10 |
| `test_mode_restores_eval` | Model starting in eval stays in eval | 10 |
| `test_mode_restored_after_exception` | Raising stub (started in train) → exception propagates, model back in train mode | 10 |
| `test_iters_must_be_positive` | `iters=0` raises `ValueError` (spec behavior, no AC row) | — |

## Implementation (after tests are red)

### `src/t2s/data.py`
- `@dataclass(frozen=True) CharData`: `train`, `val` (1-D int64 CPU tensors), `itos: str`/`stoi: dict`; `vocab_size` property; `encode`, `decode`.
- `build(text)`: `chars = sorted(set(text))`, encode whole text to one tensor, split at `int(0.9 * len(text))`.
- `_fetch(url)`: `urllib.request.urlopen(url).read()`.
- `@functools.cache load()`: if `DATA_PATH` exists → read bytes, hash, mismatch → `ValueError(f"... {DATA_PATH} ...")`, no write. Else → `_fetch`, hash bytes, mismatch → `ValueError` (nothing written); match → `mkdir(parents)`, write `NamedTemporaryFile` in same dir, `os.replace` into place. Return `build(bytes.decode("utf-8"))`.
- `get_batch(split, batch_size, block_size, device="cpu", generator=None)`: pick `d.train`/`d.val` or `ValueError`; `len < block_size+1` → `ValueError`; `ix = torch.randint(len - block_size, (batch_size,), generator=generator)` (CPU); stack `x`, `y`; `.to(device)`.
- Nothing runs at import beyond constant definitions.

### `src/t2s/eval.py`
- `estimate_loss(model, iters, batch_size, block_size)`: `iters < 1` → `ValueError`; `device = next(model.parameters()).device`; `was_training = model.training`; `try: model.eval(); with torch.no_grad(): ...` per split with `torch.Generator().manual_seed(1337)`, `F.cross_entropy(logits.view(-1, V), y.view(-1))`, mean of `.item()`s; `finally: model.train(was_training)`.

### Wrap-up
- Add a row to `notes/throughput-log.md` (times/defects left for Leo to fill) and update `notes/CURRENT.md` next step.
- Push, `gh pr create`, run `/code-review`, then stop. Leo merges.

## Verification (each run in-session, reported by command)
- `uv run pytest tests/test_data.py -k real_dataset` (AC1, needs network; downloads to `data/`)
- `uv run pytest tests/test_data.py -k "roundtrip or download or batch_contents or batch_bounds or batch_args"` (AC2–6)
- `uv run pytest tests/test_eval.py -k "uniform or mean or repeatable or mode"` (AC7–10)
- `uv run pytest -m "not network"` (AC11)
- `uv run pytest && uv run ruff check .` (AC12)
- `gh pr checks` after CI finishes (AC13)
- Stop and ask if the pinned URL fails or its hash doesn't match.
