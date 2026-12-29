"""Character-level Tiny Shakespeare: download, vocabulary, split and batches."""

import functools
import hashlib
import os
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import torch

URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/"
    "370cbcd448eb7daf32f21a6be560b70e0b33c4e3/data/tinyshakespeare/input.txt"
)
SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "tinyshakespeare.txt"


@dataclass(frozen=True)
class CharData:
    train: torch.Tensor
    val: torch.Tensor
    itos: str

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @functools.cached_property
    def _stoi(self) -> dict[str, int]:
        return {c: i for i, c in enumerate(self.itos)}

    def encode(self, s: str) -> list[int]:
        return [self._stoi[c] for c in s]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)


def build(text: str) -> CharData:
    itos = "".join(sorted(set(text)))
    stoi = {c: i for i, c in enumerate(itos)}
    ids = torch.tensor([stoi[c] for c in text], dtype=torch.int64, device="cpu")
    n = int(0.9 * len(text))
    return CharData(train=ids[:n], val=ids[n:], itos=itos)


def _fetch(url: str) -> bytes:
    with urllib.request.urlopen(url) as r:
        return r.read()


@functools.cache
def load() -> CharData:
    if DATA_PATH.exists():
        raw = DATA_PATH.read_bytes()
        if hashlib.sha256(raw).hexdigest() != SHA256:
            raise ValueError(f"SHA-256 mismatch for {DATA_PATH}; delete it to re-download")
    else:
        raw = _fetch(URL)
        if hashlib.sha256(raw).hexdigest() != SHA256:
            raise ValueError(f"SHA-256 mismatch for download from {URL}; nothing written")
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=DATA_PATH.parent)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(raw)
            os.replace(tmp, DATA_PATH)
        except BaseException:
            os.unlink(tmp)
            raise
    return build(raw.decode("utf-8"))


def get_batch(split, batch_size, block_size, device="cpu", generator=None):
    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val', got {split!r}")
    d = load()
    ids = d.train if split == "train" else d.val
    if len(ids) < block_size + 1:
        raise ValueError(
            f"{split} split has {len(ids)} characters; need at least block_size + 1 = {block_size + 1}"
        )
    ix = torch.randint(len(ids) - block_size, (batch_size,), generator=generator, device="cpu")
    x = torch.stack([ids[i : i + block_size] for i in ix])
    y = torch.stack([ids[i + 1 : i + 1 + block_size] for i in ix])
    return x.to(device), y.to(device)
