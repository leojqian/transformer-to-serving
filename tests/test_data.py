import hashlib

import pytest
import torch

from t2s import data


def distinct_text(n):
    """Text of n distinct, already-sorted characters: token id == position."""
    return "".join(chr(0x4E00 + i) for i in range(n))


@pytest.fixture
def clear_cache():
    data.load.cache_clear()
    yield
    data.load.cache_clear()


@pytest.fixture
def use_text(monkeypatch):
    """Make get_batch run on build(text) instead of the real dataset."""

    def _use(text):
        d = data.build(text)
        monkeypatch.setattr(data, "load", lambda: d)
        return d

    return _use


# --- Criterion 1: real dataset ---


@pytest.mark.network
def test_real_dataset(clear_cache):
    d = data.load()
    assert len(d.train) + len(d.val) == 1_115_394
    assert d.vocab_size == 65
    assert len(d.train) == 1_003_854
    assert len(d.val) == 111_540


# --- Criterion 2: roundtrip ---


TEXT = "First Citizen:\nBefore we proceed any further, hear me speak.\n\nAll: Speak!"


def test_roundtrip_encode_decode():
    d = data.build(TEXT)
    for s in [TEXT, "speak", "", "\n\n"]:
        assert d.decode(d.encode(s)) == s


def test_roundtrip_split_concat():
    d = data.build(TEXT)
    assert d.vocab_size == len(set(TEXT))
    assert d.decode(list(range(d.vocab_size))) == "".join(sorted(set(TEXT)))
    assert len(d.train) == int(0.9 * len(TEXT))
    assert d.train.dtype == torch.int64 and d.val.dtype == torch.int64
    assert d.decode(d.train.tolist() + d.val.tolist()) == TEXT


# --- Criterion 3: download and local file ---


@pytest.fixture
def fake_file(tmp_path, monkeypatch, clear_cache):
    """Point load() at a temp path, with a hash matching GOOD, and no network."""
    path = tmp_path / "data" / "tinyshakespeare.txt"
    good = TEXT.encode()
    monkeypatch.setattr(data, "DATA_PATH", path)
    monkeypatch.setattr(data, "SHA256", hashlib.sha256(good).hexdigest())
    calls = []

    def no_network(url):
        calls.append(url)
        raise AssertionError("network used")

    monkeypatch.setattr(data, "_fetch", no_network)
    return path, good, calls


def test_download_uses_valid_local_file(fake_file):
    path, good, calls = fake_file
    path.parent.mkdir(parents=True)
    path.write_bytes(good)
    d = data.load()
    assert d.decode(d.train.tolist() + d.val.tolist()) == TEXT
    assert calls == []


def test_download_corrupt_local_file_raises(fake_file):
    path, good, calls = fake_file
    path.parent.mkdir(parents=True)
    bad = good + b"x"
    path.write_bytes(bad)
    with pytest.raises(ValueError, match=str(path)):
        data.load()
    assert path.read_bytes() == bad
    assert calls == []


def test_download_bad_hash_leaves_no_file(fake_file, monkeypatch):
    path, good, _ = fake_file
    monkeypatch.setattr(data, "_fetch", lambda url: good + b"x")
    with pytest.raises(ValueError):
        data.load()
    assert not path.exists()
    if path.parent.exists():
        assert list(path.parent.iterdir()) == []


def test_download_good_writes_file(fake_file, monkeypatch):
    path, good, _ = fake_file
    calls = []

    def fetch(url):
        calls.append(url)
        return good

    monkeypatch.setattr(data, "_fetch", fetch)
    d = data.load()
    assert path.read_bytes() == good
    assert list(path.parent.iterdir()) == [path]
    assert d.decode(d.train.tolist() + d.val.tolist()) == TEXT
    assert calls == [data.URL]
    path.unlink()  # a second load must not touch disk or network
    assert data.load() is d
    assert len(calls) == 1


def test_download_path_is_repo_data_dir():
    repo_root = data.Path(__file__).resolve().parents[1]
    assert data.DATA_PATH == repo_root / "data" / "tinyshakespeare.txt"


# --- Criterion 4: batch contents ---


def test_batch_contents(use_text):
    d = use_text(distinct_text(200))
    B, T = 16, 8
    g = torch.Generator().manual_seed(0)
    for split, offset, n in [("train", 0, len(d.train)), ("val", len(d.train), len(d.val))]:
        x, y = data.get_batch(split, B, T, generator=g)
        assert x.shape == (B, T) and y.shape == (B, T)
        assert x.dtype == torch.int64 and y.dtype == torch.int64
        assert x.device.type == "cpu" and y.device.type == "cpu"
        for row in x:
            start = row[0].item()
            assert offset <= start and start + T + 1 <= offset + n
            assert torch.equal(row, torch.arange(start, start + T))
        assert torch.equal(y, x + 1)


def test_batch_contents_on_device(use_text):
    use_text(distinct_text(200))
    x, y = data.get_batch("train", 4, 3, device="meta")
    assert x.device.type == "meta" and y.device.type == "meta"


# --- Criterion 5: batch bounds ---


def test_batch_bounds_extremes_drawn(use_text):
    T = 6
    d = use_text(distinct_text(10))  # train is 9 characters: starts 0, 1, 2 are valid
    assert len(d.train) == T + 3
    g = torch.Generator().manual_seed(0)
    x, _ = data.get_batch("train", 2000, T, generator=g)
    assert set(x[:, 0].tolist()) == {0, 1, 2}


def test_batch_bounds_exact_and_too_short(use_text):
    d = use_text(distinct_text(20))  # train 18, val 2
    n = len(d.train)
    x, y = data.get_batch("train", 50, n - 1)
    assert (x[:, 0] == 0).all()
    assert torch.equal(y[0], torch.arange(1, n))
    with pytest.raises(ValueError):
        data.get_batch("train", 1, n)
    data.get_batch("val", 3, 1)
    with pytest.raises(ValueError):
        data.get_batch("val", 3, 2)


# --- Criterion 6: batch arguments ---


def test_batch_args_seeded_generators_match(use_text):
    use_text(distinct_text(200))
    a = data.get_batch("train", 8, 5, generator=torch.Generator().manual_seed(42))
    b = data.get_batch("train", 8, 5, generator=torch.Generator().manual_seed(42))
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    torch.manual_seed(7)
    c = data.get_batch("train", 8, 5)
    torch.manual_seed(7)
    e = data.get_batch("train", 8, 5)
    assert torch.equal(c[0], e[0]) and torch.equal(c[1], e[1])


def test_batch_args_unknown_split(use_text):
    use_text(distinct_text(200))
    with pytest.raises(ValueError):
        data.get_batch("test", 2, 3)


def test_batch_args_unknown_split_checked_before_load(monkeypatch):
    def offline():
        raise OSError("no network")

    monkeypatch.setattr(data, "load", offline)
    with pytest.raises(ValueError):
        data.get_batch("test", 2, 3)


def test_batch_args_build_is_cpu_under_other_default_device():
    torch.set_default_device("meta")
    try:
        d = data.build(TEXT)
    finally:
        torch.set_default_device(None)
    assert d.train.device.type == "cpu" and d.val.device.type == "cpu"
