"""KV memory, transfer and recompute budget behind notes/plan-validation.md.

Run: uv run python scripts/kv_budget.py

Pure arithmetic on published specs: no model is loaded and no GPU is touched, so
these are bounds and rough estimates, not measurements. Units are decimal unless
marked GiB.
"""

from dataclasses import dataclass

BLOCK = 16  # tokens per KV block (docs/spec.md, stage 1)
LAYERS, HEADS, KV_HEADS, HEAD_DIM = 28, 16, 8, 128  # the same in both models
PCIE4_X16 = 31.5e9  # bytes/s per direction, after line coding
PCIE5_X16 = 63.0e9
PCIE_EFF = 0.8  # assumed achieved share of the link for pinned copies
RUNTIME_GIB = 1.5  # assumed CUDA context, activations and fragmentation
MEM_FRACTION = 0.9  # assumed share of VRAM the engine may use


@dataclass
class Model:
    """Sizes from huggingface.co/Qwen/<name> config.json and safetensors metadata."""

    name: str
    hidden: int
    stored_params: int  # the checkpoint also stores the tied lm_head
    vocab: int = 151_936

    @property
    def params(self) -> int:
        return self.stored_params - self.vocab * self.hidden

    @property
    def body_params(self) -> int:
        """Everything except embeddings: the weights each prefill token multiplies."""
        return self.params - self.vocab * self.hidden

    def flops(self, pos: int) -> float:
        """FLOPs to compute the KV of one token that attends to `pos` earlier tokens."""
        attention = 4 * LAYERS * HEADS * HEAD_DIM * pos  # QK^T, then weights @ V
        return 2 * self.body_params + attention


@dataclass
class GPU:
    """Dense BF16 tensor FLOPS (FP32 accumulate), memory bandwidth and link rate.

    The L4 figure is 2 x its FP32 rate, as the Ada whitepaper has it for the 4090 and
    L40. The L4 page implies 121 TFLOPS dense; that would halve its recompute times.
    """

    name: str
    vram_gib: int
    flops: float
    mem_bw: float
    pcie: float


MODELS = [
    Model("Qwen3-0.6B", 1024, 751_632_384),
    Model("Qwen3-1.7B", 2048, 2_031_739_904),
]
GPUS = [
    GPU("L4", 24, 60.6e12, 300e9, PCIE4_X16),  # derived, see above
    GPU("RTX 4090", 24, 165.2e12, 1008e9, PCIE4_X16),  # Ada whitepaper
    GPU("A100 80GB", 80, 312e12, 1935e9, PCIE4_X16),  # A100 datasheet, PCIe card
    GPU("H100 SXM", 80, 989e12, 3350e9, PCIE5_X16),  # H100 product page
]

VALUES_PER_TOKEN = 2 * LAYERS * KV_HEADS * HEAD_DIM  # K and V
# FP16 needs no scales. int8/int4 carry one FP16 scale and one FP16 zero point per
# token, per head, for K and for V: 4 bytes per 128 values, or 0.25 bits per value.
BITS = {"FP16": 16.0, "int8": 8.25, "int4": 4.25}


def kv_bytes(fmt: str) -> float:
    return VALUES_PER_TOKEN * BITS[fmt] / 8


def kv_pool(gpu: GPU, model: Model) -> float:
    return (gpu.vram_gib * MEM_FRACTION - RUNTIME_GIB) * 2**30 - 2 * model.params


def break_even(gpu: GPU, model: Model, fmt: str, fixed: float) -> int:
    """Longest run starting at position 0 for which recompute beats a reload."""
    n = 0
    while n < 40_960:
        n += BLOCK
        recompute = n * model.flops(n // 2) / (gpu.flops * 0.4)  # mean position is n / 2
        if recompute > fixed + n * kv_bytes(fmt) / (gpu.pcie * PCIE_EFF):
            return n - BLOCK
    return n


def main() -> None:
    print("1. KV per token (identical for both models)")
    for fmt in BITS:
        b = kv_bytes(fmt)
        print(f"   {fmt:5} {b:9,.0f} B/token  {b * BLOCK / 1e6:6.3f} MB per {BLOCK}-token block")

    print("\n2. Tokens that fit after FP16 weights, and concurrent requests before pressure")
    print(f"   {'GPU':10}{'model':12}{'KV':6}{'pool GiB':>9}{'tokens':>11}{'@2K':>6}{'@8K':>6}{'@32K':>6}")
    for gpu in GPUS:
        for m in MODELS:
            for fmt in BITS:
                pool = kv_pool(gpu, m)
                n = int(pool // kv_bytes(fmt))
                fits = "".join(f"{n // c:6}" for c in (2048, 8192, 32768))
                print(f"   {gpu.name:10}{m.name:12}{fmt:6}{pool / 2**30:9.1f}{n:11,}{fits}")

    print(f"\n3. One {BLOCK}-token block: transfer vs recompute (us), at {PCIE_EFF:.0%} of link rate")
    print("   Recompute at 40% of peak FLOPS, as a share of a large prefill batch.")
    print("   'alone' = lower bound if the block is recomputed by itself: one read of the weights.")
    print(f"   {'GPU':10}{'model':12}{'FP16':>7}{'int4':>7} |{'pos 0':>7}{'8K':>7}{'32K':>7}{'alone':>8}")
    for gpu in GPUS:
        for m in MODELS:
            move = [BLOCK * kv_bytes(f) / (gpu.pcie * PCIE_EFF) * 1e6 for f in ("FP16", "int4")]
            comp = [BLOCK * m.flops(p) / (gpu.flops * 0.4) * 1e6 for p in (0, 8192, 32768)]
            alone = 2 * m.body_params / gpu.mem_bw * 1e6
            print(
                f"   {gpu.name:10}{m.name:12}{move[0]:7.0f}{move[1]:7.0f} |"
                f"{comp[0]:7.0f}{comp[1]:7.0f}{comp[2]:7.0f}{alone:8.0f}"
            )

    print("\n4. Share of peak FLOPS that recompute must reach to tie with a CPU reload")
    print("   Above 100% = recompute cannot win on link time. Plausible in practice: 30-60%.")
    print("   Assumes the host copy exists. If the block must also be copied out first, and that")
    print("   copy is charged to the action, halve every figure.")
    print(f"   {'':22}{'FP16 reload':^24}{'int4 reload':^24}")
    print(f"   {'GPU':10}{'model':12}" + f"{'pos 0':>8}{'8K':>8}{'32K':>8}" * 2)
    for gpu in GPUS:
        for m in MODELS:
            row = ""
            for fmt in ("FP16", "int4"):
                rate = gpu.pcie * PCIE_EFF / kv_bytes(fmt)  # tokens/s over the link
                row += "".join(f"{m.flops(p) * rate / gpu.flops:8.0%}" for p in (0, 8192, 32768))
            print(f"   {gpu.name:10}{m.name:12}{row}")

    print("\n5. What separates GPU classes, and the link speed (GB/s) below which recompute wins")
    print("   Qwen3-0.6B, recompute at 40% of peak, reload only.")
    print(f"   {'':37}{'position 0':^18}{'position 8K':^18}")
    print(f"   {'GPU':10}{'FLOPS/PCIe byte':>16}{'link GB/s':>11}" + f"{'vs FP16':>9}{'vs int4':>9}" * 2)
    for gpu in GPUS:
        ties = "".join(
            f"{gpu.flops * 0.4 / MODELS[0].flops(p) * kv_bytes(f) / 1e9:9.1f}"
            for p in (0, 8192)
            for f in ("FP16", "int4")
        )
        print(f"   {gpu.name:10}{gpu.flops / gpu.pcie:16,.0f}{gpu.pcie * PCIE_EFF / 1e9:11.1f}{ties}")

    print("\n6. Longest run from position 0 (tokens) that is faster to recompute than to reload,")
    print("   when each reload also pays a fixed cost. Qwen3-0.6B, recompute at 40% of peak.")
    print("   145 ms is Downshift's measured offload stall (Qwen3-8B, RTX PRO 6000, busy engine).")
    print(f"   {'GPU':10}{'fixed ms':>9}{'vs FP16':>9}{'vs int4':>9}")
    for gpu in GPUS:
        for fixed in (0.005, 0.050, 0.145):
            runs = "".join(f"{break_even(gpu, MODELS[0], f, fixed):9,}" for f in ("FP16", "int4"))
            print(f"   {gpu.name:10}{fixed * 1e3:9.0f}{runs}")


if __name__ == "__main__":
    main()
