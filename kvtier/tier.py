"""Analytic memory-tier model: turn cache hits into TTFT / TPOT / SLO numbers.

The model is deliberately small enough to argue about in an interview:

  TTFT  = queue + recompute(miss tokens) + restore(hit tokens from tier L)
  TPOT  = (weights + KV read per step) / device bandwidth
  break-even: restore is worth it while transfer_time < recompute_time

Measured runs calibrate two scalars (`flops_eff`, `link_eff`); everything the
report extrapolates to HBM4 / CXL comes from the calibrated form, and is labelled
model-predicted.
"""

from __future__ import annotations

from dataclasses import dataclass

from .kvcalc import GiB, GPUSpec, ModelSpec


@dataclass(frozen=True)
class TierSpec:
    name: str
    capacity_bytes: float
    bw: float  # bytes/s
    latency_us: float
    fixed_ms: float = 0.3  # lookup + DMA setup per restore call; calibratable

    def restore_ms(self, nbytes: float, chunk_bytes: float = 2 * 1024**2) -> float:
        """Transfer time including one latency per chunk (small blocks hurt)."""
        if nbytes <= 0:
            return 0.0
        chunks = max(1.0, nbytes / chunk_bytes)
        return self.fixed_ms + nbytes / self.bw * 1e3 + chunks * self.latency_us / 1e3


# Nominal figures; CXL + HBM4 rows are planning assumptions, not measured.
TIERS = {
    "hbm-3090ti": TierSpec("GDDR6X 24GB (RTX 3090 Ti)", 24 * GiB, 1008e9, 0.5, 0.05),
    "hbm3e-h100": TierSpec("HBM3 80GB (H100)", 80 * GiB, 3350e9, 0.5, 0.05),
    "hbm4-assumed": TierSpec("HBM4 (assumed)", 288 * GiB, 10000e9, 0.5, 0.05),
    "dram-pcie4": TierSpec("Host DRAM over PCIe 4.0 x16", 128 * GiB, 25e9, 10.0, 0.3),
    "dram-pcie5": TierSpec("Host DRAM over PCIe 5.0 x16", 512 * GiB, 50e9, 8.0, 0.25),
    "cxl-pool": TierSpec("CXL memory pool (assumed)", 2048 * GiB, 64e9, 40.0, 0.5),
    "nvme": TierSpec("NVMe SSD", 8192 * GiB, 6e9, 120.0, 3.0),
    # Jetson AGX Orin: CPU and GPU share one LPDDR5 pool, so there is no link.
    # Measured (calibration_orin.json): pinned cudaMemcpy within the pool runs on the
    # copy engine at 35.8 GB/s, 0.047 ms per call (jetson_clocks pinned). That per-call
    # cost is all the measurement resolves, so it sits in fixed_ms and latency_us is 0.
    "unified-lpddr5": TierSpec("Unified LPDDR5, explicit copy (Orin, measured)",
                               64 * GiB, 35.8e9, 0.0, 0.047),
    # Design-dependent bound, NOT a measurement: an engine that maps KV in place on
    # the shared pool copies nothing, so restore is the per-call fixed cost only.
    "unified-zerocopy": TierSpec("Unified LPDDR5, zero-copy (bound, not measured)",
                                 64 * GiB, float("inf"), 0.0, 0.047),
}


@dataclass
class Calibration:
    """Scalars fitted from measured runs; defaults are honest guesses."""
    flops_eff: float = 0.35      # fraction of peak dense FP16 reached during prefill
    link_eff: float = 1.0        # TierSpec.bw already de-rated, so 1.0
    bw_eff: float = 0.80         # fraction of peak device bandwidth seen in decode
    queue_ms: float = 0.0
    overhead_ms: float = 5.0     # scheduler + sampling + detokenise, per request
    decode_overhead_ms: float = 0.0  # per-step runtime cost on top of the byte floor
    source: str = "assumed"

    def as_row(self) -> dict:
        return vars(self) | {}

    @classmethod
    def from_measurement(cls, payload: dict, decode_overhead_ms: float = 0.0) -> "Calibration":
        """Build from results/calibration.json (kvtier.hwbench).

        Prefill takes the model-level fit (a real forward pass includes everything
        the GEMM microbenchmark leaves out). Decode takes the *microbenchmark*
        bandwidth, because a model-level decode fit would fold the framework's
        per-step overhead into a number that pretends to be bandwidth. That
        overhead is measured separately and only applied if asked for
        (`decode_overhead_ms`), since it is a property of the runtime, not the GPU.
        """
        flops = payload.get("flops_eff_model") or payload.get("flops_eff") or 0.35
        bw = payload.get("bw_eff") or 0.80
        return cls(flops_eff=float(flops), bw_eff=float(bw),
                   decode_overhead_ms=float(decode_overhead_ms),
                   source=f"measured {payload.get('measured_at', '')} on "
                          f"{payload.get('gpu_name_measured', '?')}")


def tiers_from_measurement(payload: dict) -> dict[str, TierSpec]:
    """Replace the host-DRAM row with the measured PCIe path, keep the rest."""
    tiers = dict(TIERS)
    bw = payload.get("link_gbps")
    if bw:
        base = TIERS["dram-pcie4"]
        tiers["dram-pcie4"] = TierSpec(f"Host DRAM over PCIe (measured {bw:.1f} GB/s)",
                                       base.capacity_bytes, bw * 1e9, base.latency_us,
                                       float(payload.get("link_fixed_ms", base.fixed_ms)))
    return tiers


def tpot_ms(model: ModelSpec, gpu: GPUSpec, kv_tokens: int, dtype: str = "bf16",
            kv_dtype: str | None = None, cal: Calibration = Calibration()) -> float:
    """Decode is memory bound: every step reads all weights + all live KV.

    `cal.decode_overhead_ms` is the runtime's per-step cost on top of that floor
    (HF eager adds tens of ms; an optimised server with CUDA graphs adds ~1-3).
    """
    kv_bytes = model.kv_bytes(kv_tokens, kv_dtype or dtype)
    read = model.weight_bytes(dtype) + kv_bytes
    return read / (gpu.hbm_bw * cal.bw_eff) * 1e3 + cal.decode_overhead_ms


def prefill_ms(model: ModelSpec, gpu: GPUSpec, tokens: int,
               cal: Calibration = Calibration()) -> float:
    if tokens <= 0:
        return 0.0
    return model.prefill_flops(tokens) / (gpu.dense_fp16_flops * cal.flops_eff) * 1e3


def ttft_ms(model: ModelSpec, gpu: GPUSpec, miss_tokens: int, tier_hits: dict[str, int],
            dtype: str = "bf16", cal: Calibration = Calibration()) -> float:
    """tier_hits: {tier_key: tokens restored from that tier} (GPU hits cost ~0)."""
    t = cal.queue_ms + cal.overhead_ms + prefill_ms(model, gpu, miss_tokens, cal)
    bpt = model.kv_bytes_per_token(dtype)
    for key, tokens in tier_hits.items():
        if tokens:
            t += TIERS[key].restore_ms(tokens * bpt) / cal.link_eff
    return t


def breakeven_tokens(model: ModelSpec, gpu: GPUSpec, tier: str,
                     cal: Calibration = Calibration()) -> int:
    """Smallest prefix where restoring KV beats recomputing it.

    Below it, offloading is pure overhead; above it, offload wins and keeps
    winning because recompute grows super-linearly while transfer stays linear.
    """
    lo, hi = 1, 1 << 22
    spec = TIERS[tier]
    bpt = model.kv_bytes_per_token()
    while lo < hi:
        mid = (lo + hi) // 2
        if spec.restore_ms(mid * bpt) < prefill_ms(model, gpu, mid, cal):
            hi = mid
        else:
            lo = mid + 1
    return lo


def slo_attainment(ttfts: list[float], tpots: list[float], ttft_slo_ms: float,
                   tpot_slo_ms: float) -> dict:
    """DistServe-style goodput: a request counts only if it meets *both* SLOs."""
    n = len(ttfts) or 1
    good = sum(1 for a, b in zip(ttfts, tpots) if a <= ttft_slo_ms and b <= tpot_slo_ms)
    return {
        "requests": len(ttfts),
        "ttft_slo_ms": ttft_slo_ms,
        "tpot_slo_ms": tpot_slo_ms,
        "ttft_ok": round(sum(1 for a in ttfts if a <= ttft_slo_ms) / n, 4),
        "tpot_ok": round(sum(1 for b in tpots if b <= tpot_slo_ms) / n, 4),
        "attainment": round(good / n, 4),
    }


def predict_trace(model: ModelSpec, gpu: GPUSpec, per_request: list[tuple[int, int, int]],
                  block_size: int, l2_tier: str = "dram-pcie4",
                  cal: Calibration = Calibration()) -> list[float]:
    """TTFT per request from simulator output (l1_blocks, l2_blocks, miss_blocks)."""
    out = []
    for l1, l2, miss in per_request:
        out.append(ttft_ms(model, gpu, miss * block_size, {l2_tier: l2 * block_size},
                           cal=cal))
    return out


def demo() -> None:
    from .kvcalc import GPUS, MODELS
    m, g = MODELS["qwen3-8b"], GPUS["rtx3090ti"]

    t1 = tpot_ms(m, g, kv_tokens=0)
    assert 15 < t1 < 30, t1                      # ~16 ms weight-read floor
    assert tpot_ms(m, g, 30000) > t1             # live KV slows decode
    assert tpot_ms(m, g, 30000, kv_dtype="fp8") < tpot_ms(m, g, 30000)

    # recomputing 8K tokens costs ~1 s; restoring the same KV over PCIe is ~50 ms
    rec = prefill_ms(m, g, 8192)
    res = TIERS["dram-pcie4"].restore_ms(m.kv_bytes(8192))
    assert rec > 10 * res, (rec, res)

    be = breakeven_tokens(m, g, "dram-pcie4")
    assert 0 < be < 20000, be
    assert breakeven_tokens(m, g, "nvme") > be   # slower tier needs longer prefixes

    hit = ttft_ms(m, g, 0, {"dram-pcie4": 8192})
    miss = ttft_ms(m, g, 8192, {})
    assert hit < miss
    s = slo_attainment([100, 900], [20, 20], 500, 50)
    assert s["attainment"] == 0.5, s
    print(f"tier demo OK: breakeven={be} tokens, recompute8k={rec:.0f}ms, "
          f"restore8k={res:.0f}ms, tpot_floor={t1:.1f}ms")


if __name__ == "__main__":
    demo()
