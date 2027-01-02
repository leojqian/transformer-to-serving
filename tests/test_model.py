import pytest
import torch
import torch.nn.functional as F

from t2s.model import BigramLanguageModel

V = 65

on_each_device = pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="mps isn't available"
            ),
        ),
    ],
)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return BigramLanguageModel(V)


def random_ids(B, T):
    return torch.randint(V, (B, T), generator=torch.Generator().manual_seed(1))


def loss_of(model, x, y):
    return F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))


@on_each_device
@pytest.mark.parametrize("B, T", [(1, 1), (4, 8)])
def test_logits_shape(model, device, B, T):
    x = random_ids(B, T).to(device)
    logits = model.to(device)(x)
    assert isinstance(logits, torch.Tensor)
    assert logits.shape == (B, T, V)
    assert logits.is_floating_point()
    assert logits.device == x.device


@torch.no_grad()
def test_no_future_leak(model):
    x = random_ids(4, 8)
    logits = model(x)
    for t in range(8):
        changed = x.clone()
        changed[:, t + 1 :] = (x[:, t + 1 :] + 1) % V  # every later token differs
        diff = model(changed)[:, : t + 1] - logits[:, : t + 1]
        assert diff.abs().max() <= 1e-5, f"position {t} or earlier sees later tokens"


def test_initial_loss(model):
    ids = random_ids(32, 33)
    assert 4.0 < loss_of(model, ids[:, :-1], ids[:, 1:]).item() < 5.0


def test_learns_fixed_batch(model):
    x = (random_ids(4, 1) + torch.arange(8)) % V
    y = (x + 1) % V
    start = loss_of(model, x, y).item()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(500):
        optimizer.zero_grad()
        loss_of(model, x, y).backward()
        optimizer.step()
    assert loss_of(model, x, y).item() <= 0.1 * start


@on_each_device
@pytest.mark.parametrize("n", [0, 1, 20])
def test_generate_shape(model, device, n):
    prompt = random_ids(2, 3).to(device)
    # Pass a copy, so changing the prompt in place would be caught.
    out = model.to(device).generate(prompt.clone(), n)
    assert out.shape == (2, 3 + n)
    assert out.device == prompt.device
    assert torch.equal(out[:, :3], prompt)
    assert ((out >= 0) & (out < V)).all()


def test_generate_last_position(model, monkeypatch):
    def count_up(idx):
        return 100.0 * F.one_hot((idx + 1) % V, V)

    monkeypatch.setattr(model, "forward", count_up)
    out = model.generate(torch.tensor([[30, 7, 10], [5, 60, 40]]), 10)
    assert out[:, 3:].tolist() == [list(range(11, 21)), list(range(41, 51))]


def test_generate_full_context(model, monkeypatch):
    def running_sum(idx):
        return 100.0 * F.one_hot(idx.cumsum(1) % V, V)

    monkeypatch.setattr(model, "forward", running_sum)
    out = model.generate(torch.tensor([[1, 2, 3]]), 5)
    assert out[0, 3:].tolist() == [6, 12, 24, 48, 31]


def test_generate_samples(model, monkeypatch):
    probs = torch.tensor([0.2, 0.3, 0.5])
    monkeypatch.setattr(model, "forward", lambda idx: probs.log().expand(*idx.shape, 3))
    prompt = torch.zeros(5000, 1, dtype=torch.long)
    out = model.generate(prompt, 1, generator=torch.Generator().manual_seed(0))
    freqs = torch.bincount(out[:, -1], minlength=3) / 5000
    assert (freqs - probs).abs().max() <= 0.05


def test_generate_seeded(model):
    def generate(seed, global_seed):
        torch.manual_seed(global_seed)
        before = torch.get_rng_state()
        g = torch.Generator().manual_seed(seed)
        out = model.generate(random_ids(2, 3), 20, generator=g)
        assert torch.equal(torch.get_rng_state(), before)
        return out

    first = generate(seed=0, global_seed=1)
    assert torch.equal(generate(seed=0, global_seed=2), first)
    assert not torch.equal(generate(seed=3, global_seed=1), first)


def test_generate_no_grad(model, monkeypatch):
    forward = model.forward
    grad_enabled = []

    def spy(idx):
        grad_enabled.append(torch.is_grad_enabled())
        return forward(idx)

    monkeypatch.setattr(model, "forward", spy)
    model.generate(random_ids(2, 3), 5)
    assert grad_enabled and not any(grad_enabled)
    assert torch.is_grad_enabled()
