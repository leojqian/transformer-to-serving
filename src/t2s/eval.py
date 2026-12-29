"""Repeatable loss estimate on fixed, seeded batches."""

import torch
import torch.nn.functional as F

from t2s import data

SEED = 1337


def estimate_loss(model, iters, batch_size, block_size) -> dict[str, float]:
    if iters < 1:
        raise ValueError(f"iters must be at least 1, got {iters}")
    device = next(model.parameters()).device
    was_training = model.training
    out = {}
    try:
        model.eval()
        with torch.no_grad():
            for split in ("train", "val"):
                g = torch.Generator().manual_seed(SEED)
                total = 0.0
                for _ in range(iters):
                    x, y = data.get_batch(split, batch_size, block_size, device, g)
                    logits = model(x)
                    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
                    total += loss.item()
                out[split] = total / iters
    finally:
        model.train(was_training)
    return out
