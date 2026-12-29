import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from t2s import data
from t2s.eval import estimate_loss

V = 30
TEXT = "".join(chr(0x4E00 + i % V) for i in range(400))


@pytest.fixture(autouse=True)
def tiny_data(monkeypatch):
    d = data.build(TEXT)
    monkeypatch.setattr(data, "load", lambda: d)
    return d


class ZeroLogits(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.vocab_size = vocab_size
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return torch.zeros(*x.shape, self.vocab_size)


class TokenDependent(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.emb = nn.Embedding(vocab_size, vocab_size)
        with torch.no_grad():
            self.emb.weight.copy_(torch.randn(vocab_size, vocab_size, generator=g))

    def forward(self, x):
        return self.emb(x)


class Recorder(ZeroLogits):
    def __init__(self, vocab_size, fail=False):
        super().__init__(vocab_size)
        self.fail = fail
        self.seen = []

    def forward(self, x):
        self.seen.append((self.training, torch.is_grad_enabled()))
        if self.fail:
            raise RuntimeError("boom")
        return super().forward(x)


def test_uniform_zero_logits(tiny_data):
    assert tiny_data.vocab_size == V
    out = estimate_loss(ZeroLogits(V), iters=3, batch_size=4, block_size=8)
    assert set(out) == {"train", "val"}
    for v in out.values():
        assert isinstance(v, float)
        assert abs(v - math.log(V)) < 1e-5


def test_mean_matches_manual():
    model = TokenDependent(V)
    iters, B, T = 5, 3, 7
    out = estimate_loss(model, iters=iters, batch_size=B, block_size=T)
    for split in ["train", "val"]:
        g = torch.Generator().manual_seed(1337)
        losses = []
        with torch.no_grad():
            for _ in range(iters):
                x, y = data.get_batch(split, B, T, generator=g)
                logits = model(x)
                losses.append(F.cross_entropy(logits.reshape(-1, V), y.reshape(-1)).item())
        assert len(set(losses)) > 1  # the stub's loss really differs by batch
        assert abs(out[split] - sum(losses) / iters) < 1e-5


def test_repeatable_and_global_rng_untouched():
    model = TokenDependent(V)
    before = torch.get_rng_state()
    a = estimate_loss(model, iters=4, batch_size=2, block_size=5)
    b = estimate_loss(model, iters=4, batch_size=2, block_size=5)
    after = torch.get_rng_state()
    assert a == b
    assert torch.equal(before, after)


def test_repeatable_uses_own_generator(monkeypatch):
    real = data.get_batch
    gens = []

    def spy(*args, **kwargs):
        g = kwargs["generator"] if "generator" in kwargs else args[4]
        gens.append(g)
        return real(*args, **kwargs)

    monkeypatch.setattr(data, "get_batch", spy)
    estimate_loss(TokenDependent(V), iters=2, batch_size=2, block_size=4)
    assert len(gens) == 4
    assert all(g is not None and g is not torch.default_generator for g in gens)
    assert gens[0] is not gens[2]  # a fresh generator per split


def test_mode_eval_and_no_grad_restores_train():
    model = Recorder(V)
    model.train()
    estimate_loss(model, iters=2, batch_size=2, block_size=4)
    assert model.seen and all(s == (False, False) for s in model.seen)
    assert model.training
    assert torch.is_grad_enabled()


def test_mode_restores_eval():
    model = Recorder(V)
    model.eval()
    estimate_loss(model, iters=2, batch_size=2, block_size=4)
    assert all(s == (False, False) for s in model.seen)
    assert not model.training


def test_mode_restored_after_exception():
    model = Recorder(V, fail=True)
    model.train()
    with pytest.raises(RuntimeError, match="boom"):
        estimate_loss(model, iters=2, batch_size=2, block_size=4)
    assert model.training
    assert torch.is_grad_enabled()


class DeviceRecorder(ZeroLogits):
    def forward(self, x):
        self.device = x.device
        raise RuntimeError("stop after one batch")


def test_uses_model_device():
    model = DeviceRecorder(V).to("meta")
    with pytest.raises(RuntimeError):
        estimate_loss(model, iters=1, batch_size=2, block_size=4)
    assert model.device.type == "meta"


def test_iters_must_be_positive():
    with pytest.raises(ValueError):
        estimate_loss(ZeroLogits(V), iters=0, batch_size=2, block_size=4)
