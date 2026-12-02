"""KV cache / memory arithmetic. Single source of truth for every byte number in the repo.

KV bytes per token = 2 (K and V) * layers * kv_heads * head_dim * dtype_bytes
"""

from __future__ import annotations

from dataclasses import dataclass

GiB = 1024**3
MiB = 1024**2
KiB = 1024

DTYPE_BYTES = {"fp32": 4, "bf16": 2, "fp16": 2, "fp8": 1, "int8": 1, "int4": 0.5}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    layers: int
    q_heads: int
    kv_heads: int
    head_dim: int
    hidden: int
    params: float  # total parameters
    max_ctx: int

    def kv_bytes_per_token(self, dtype: str = "bf16") -> float:
        return 2 * self.layers * self.kv_heads * self.head_dim * DTYPE_BYTES[dtype]

    def kv_bytes(self, tokens: int, dtype: str = "bf16") -> float:
        return tokens * self.kv_bytes_per_token(dtype)

    def kv_tokens_for(self, capacity_bytes: float, dtype: str = "bf16") -> int:
        """How many tokens of KV fit in `capacity_bytes`."""
        return int(capacity_bytes // self.kv_bytes_per_token(dtype))

    def block_bytes(self, block_size: int = 16, dtype: str = "bf16") -> float:
        return block_size * self.kv_bytes_per_token(dtype)

    def weight_bytes(self, dtype: str = "bf16") -> float:
        return self.params * DTYPE_BYTES[dtype]

    def gqa_saving(self) -> float:
        """KV reduction factor vs. multi-head attention (MHA)."""
        return self.q_heads / self.kv_heads

    def prefill_flops(self, tokens: int) -> float:
        """~2*N*T for the GEMMs + attention term (2*L*T^2*hidden)."""
        return 2 * self.params * tokens + 2 * self.layers * tokens * tokens * self.hidden


MODELS = {
    # Qwen3 dense: head_dim 128, 8 KV heads (GQA) across the family.
    "qwen3-8b": ModelSpec("qwen3-8b", 36, 32, 8, 128, 4096, 8.19e9, 40960),
    "qwen3-4b": ModelSpec("qwen3-4b", 36, 32, 8, 128, 2560, 4.02e9, 40960),
    "qwen3-1.7b": ModelSpec("qwen3-1.7b", 28, 16, 8, 128, 2048, 1.72e9, 40960),
    "llama-3.1-8b": ModelSpec("llama-3.1-8b", 32, 32, 8, 128, 4096, 8.03e9, 131072),
    "llama-3.2-1b": ModelSpec("llama-3.2-1b", 16, 32, 8, 64, 2048, 1.24e9, 131072),
    # Qwen2.5: geometry read from each checkpoint's config.json; params derived from
    # that geometry (QKV bias, untied lm_head on 7B, tied on 1.5B), not a press figure.
    # Measured on Orin because transformers <= 4.46 (Python 3.8, JetPack 5) has no Qwen3.
    "qwen2.5-7b": ModelSpec("qwen2.5-7b", 28, 28, 4, 128, 3584, 7_615_616_512, 32768),
    "qwen2.5-1.5b": ModelSpec("qwen2.5-1.5b", 28, 12, 2, 128, 1536, 1_543_714_304, 32768),
}


@dataclass(frozen=True)
class GPUSpec:
    name: str
    vram_bytes: float
    hbm_bw: float  # bytes/s of device memory bandwidth
    dense_fp16_flops: float  # FP16 tensor core, FP32 accumulate
    link_bw: float  # host<->device bytes/s (PCIe, measured-ish)
    link_latency_us: float
    flash_attention: bool

    def ridge_point(self) -> float:
        """Roofline ridge point in FLOP/byte."""
        return self.dense_fp16_flops / self.hbm_bw


GPUS = {
    # 3090 Ti: 384-bit * 21 Gbps = 1008 GB/s. 80 TFLOPS is FP16 w/ FP32 accumulate.
    # link_bw is measured on the test host (pinned H2D, PCIe 3.0 x16), not the spec
    # number: nvidia-smi reports pcie.link.gen.max = 3 on this board/slot.
    "rtx3090ti": GPUSpec("RTX 3090 Ti", 24 * GiB, 1008e9, 80e12, 11.7e9, 10.0, True),
    # T4 (SM75): no FlashAttention in vLLM -> Triton fallback, no bf16, no FP8 KV.
    "t4": GPUSpec("Tesla T4", 16 * GiB, 320e9, 65e12, 11e9, 15.0, False),
    "h100": GPUSpec("H100 SXM", 80 * GiB, 3350e9, 990e12, 60e9, 5.0, True),
    # Jetson AGX Orin 64GB (SM87): one LPDDR5 pool (256-bit * 6400 MT/s = 204.8 GB/s)
    # shared by CPU and GPU, so "VRAM" is the whole pool and there is no PCIe hop.
    # 42.5 TFLOPS: NVIDIA lists "43 dense / 85 sparse FP16 TFLOPs" for the GPU tensor
    # cores (DLAs are INT8-only and not included); accumulate precision is not stated.
    # link_bw is the measured in-pool copy-engine rate (calibration_orin.json).
    "orin-agx-64": GPUSpec("Jetson AGX Orin 64GB", 64 * GiB, 204.8e9, 42.5e12, 35.8e9, 1.0, True),
}


def kv_capacity_after_weights(gpu: GPUSpec, model: ModelSpec, dtype: str = "bf16",
                              overhead_frac: float = 0.08) -> float:
    """Bytes left for KV cache after weights + activation/cudagraph overhead."""
    return max(0.0, gpu.vram_bytes * (1 - overhead_frac) - model.weight_bytes(dtype))


def fmt_bytes(n: float) -> str:
    for unit, div in (("GiB", GiB), ("MiB", MiB), ("KiB", KiB)):
        if abs(n) >= div:
            return f"{n / div:.2f} {unit}"
    return f"{n:.0f} B"


def demo() -> None:
    m = MODELS["qwen3-8b"]
    assert m.kv_bytes_per_token("bf16") == 147456, m.kv_bytes_per_token()
    assert m.kv_bytes_per_token("fp8") == 73728
    assert MODELS["llama-3.2-1b"].kv_bytes_per_token() == 32768
    assert m.gqa_saving() == 4
    gpu = GPUS["rtx3090ti"]
    free = kv_capacity_after_weights(gpu, m)
    tok = m.kv_tokens_for(free)
    assert 10_000 < tok < 60_000, tok
    print(f"{m.name}: {m.kv_bytes_per_token() / KiB:.0f} KiB/token, "
          f"512-token block = {fmt_bytes(m.block_bytes(512))}")
    print(f"{gpu.name}: weights {fmt_bytes(m.weight_bytes())} -> KV room "
          f"{fmt_bytes(free)} = {tok:,} tokens; ridge {gpu.ridge_point():.0f} FLOP/B")
    print("kvcalc demo OK")


if __name__ == "__main__":
    demo()
