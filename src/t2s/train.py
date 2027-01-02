import torch
import torch.nn.functional as F

from t2s import data
from t2s.eval import estimate_loss
from t2s.model import BigramLanguageModel

BATCH_SIZE = 32
BLOCK_SIZE = 8
STEPS = 3000
EVAL_EVERY = 300
LR = 1e-2
SEED = 1337


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(SEED)
    batch_rng = torch.Generator().manual_seed(SEED)

    text = data.load()
    model = BigramLanguageModel(text.vocab_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    for step in range(STEPS + 1):
        if step % EVAL_EVERY == 0:
            losses = estimate_loss(model, 50, BATCH_SIZE, BLOCK_SIZE)
            print(f"step {step}: train {losses['train']:.3f}, val {losses['val']:.3f}")

        x, y = data.get_batch("train", BATCH_SIZE, BLOCK_SIZE, device, batch_rng)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    start = torch.tensor([text.encode("\n")], device=device)
    sample_rng = torch.Generator(device=device).manual_seed(SEED)
    out = model.generate(start, max_new_tokens=300, generator=sample_rng)
    print(text.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
