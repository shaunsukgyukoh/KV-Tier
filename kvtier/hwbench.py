"""Hardware measurement on the real GPU. Calibrates the analytic model in tier.py.

    python -m kvtier.cli calibrate                      # microbenchmarks only
    python -m kvtier.cli calibrate --hf Qwen/Qwen3-1.7B # + real prefill/decode

Three microbenchmarks fix the two scalars the model guesses at:

    bw_eff     = measured device read bandwidth / spec bandwidth
    flops_eff  = measured dense FP16 GEMM / spec FP16 tensor FLOPS
    link bw    = measured pinned host->device bandwidth (and its chunk-size curve)

Then, if a model is given, it measures real prefill and decode and reports the
prediction error. Nothing here is imported by the offline path: this file is the
only one that needs CUDA.
"""

from __future__ import annotations

import json
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .kvcalc import GPUS, MODELS, GiB, MiB, ModelSpec

CALIBRATION_PATH = Path(__file__).resolve().parent.parent / "results" / "calibration.json"


def _torch():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available in this interpreter — see docs/07-OPERATIONS.md")
    return torch


def _timed(fn, warmup: int = 3, iters: int = 10) -> float:
    """Median seconds per call, measured with CUDA events."""
    torch = _torch()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / 1e3)
    times.sort()
    return times[len(times) // 2]


def measure_read_bandwidth(size_bytes: int = 2 * 1024**3) -> dict:
    """Decode reads weights + KV every step, so read bandwidth is the TPOT floor."""
    torch = _torch()
    n = size_bytes // 2
    x = torch.empty(n, dtype=torch.float16, device="cuda").normal_()
    out = torch.empty((), dtype=torch.float32, device="cuda")

    def read():
        torch.sum(x, dim=0, dtype=torch.float32, out=out)

    secs = _timed(read)
    return {"bytes": size_bytes, "seconds": secs, "gbps": size_bytes / secs / 1e9}


def measure_copy_bandwidth(size_bytes: int = 1024**3) -> dict:
    """Read+write bandwidth, reported separately because vendors quote this one."""
    torch = _torch()
    n = size_bytes // 2
    a = torch.empty(n, dtype=torch.float16, device="cuda").normal_()
    b = torch.empty_like(a)
    secs = _timed(lambda: b.copy_(a))
    return {"bytes": size_bytes, "seconds": secs, "gbps": 2 * size_bytes / secs / 1e9}


def measure_gemm(n: int = 8192) -> dict:
    """Dense FP16 GEMM: the prefill-side ceiling."""
    torch = _torch()
    a = torch.empty((n, n), dtype=torch.float16, device="cuda").normal_()
    b = torch.empty((n, n), dtype=torch.float16, device="cuda").normal_()
    c = torch.empty((n, n), dtype=torch.float16, device="cuda")
    secs = _timed(lambda: torch.matmul(a, b, out=c), warmup=5, iters=10)
    return {"n": n, "seconds": secs, "tflops": 2 * n**3 / secs / 1e12}


def measure_pcie(chunks=(64 * 1024, 512 * 1024, 2 * MiB, 16 * MiB, 256 * MiB)) -> dict:
    """Host->device bandwidth by transfer size: this is the KV restore path."""
    torch = _torch()
    rows = []
    for chunk in chunks:
        host = torch.empty(chunk // 2, dtype=torch.float16, pin_memory=True)
        dev = torch.empty_like(host, device="cuda")
        secs = _timed(lambda: dev.copy_(host, non_blocking=True), warmup=5, iters=20)
        rows.append({"chunk_bytes": chunk, "ms": secs * 1e3, "gbps": chunk / secs / 1e9})
    best = max(r["gbps"] for r in rows)
    # fixed per-call cost, read off the smallest transfer
    small = rows[0]
    fixed_ms = max(0.0, small["ms"] - small["chunk_bytes"] / (best * 1e9) * 1e3)
    return {"by_chunk": rows, "peak_gbps": best, "fixed_ms": round(fixed_ms, 4)}


@dataclass
class Calibration:
    """Measured scalars, written to results/calibration.json."""
    gpu: str = ""
    gpu_name_measured: str = ""
    bw_eff: float = 0.0
    flops_eff: float = 0.0
    read_gbps: float = 0.0
    copy_gbps: float = 0.0
    gemm_tflops: float = 0.0
    link_gbps: float = 0.0
    link_fixed_ms: float = 0.0
    overhead_ms: float = 5.0
    kv_bytes_per_token_measured: float = 0.0
    prefill_points: str = ""
    decode_points: str = ""
    notes: str = ""
    host: str = ""


def microbenchmarks(gpu_key: str = "rtx3090ti") -> Calibration:
    torch = _torch()
    spec = GPUS[gpu_key]
    read = measure_read_bandwidth()
    copy = measure_copy_bandwidth()
    gemm = measure_gemm()
    pcie = measure_pcie()
    return Calibration(
        gpu=gpu_key,
        gpu_name_measured=torch.cuda.get_device_name(0),
        bw_eff=round(read["gbps"] * 1e9 / spec.hbm_bw, 4),
        flops_eff=round(gemm["tflops"] * 1e12 / spec.dense_fp16_flops, 4),
        read_gbps=round(read["gbps"], 1),
        copy_gbps=round(copy["gbps"], 1),
        gemm_tflops=round(gemm["tflops"], 1),
        link_gbps=round(pcie["peak_gbps"], 2),
        link_fixed_ms=pcie["fixed_ms"],
        host=f"{platform.python_version()} / torch {torch.__version__}",
        notes=json.dumps({"pcie_by_chunk": pcie["by_chunk"]}),
    )


# ---------------------------------------------------------------------------
# Real model: prefill, decode, and the actual size of a KV cache
# ---------------------------------------------------------------------------

def _kv_bytes_from_cache(cache) -> float:
    """Total bytes held by a HF cache object, across transformers versions."""
    tensors = []
    for attr in ("key_cache", "value_cache"):
        tensors += list(getattr(cache, attr, []) or [])
    if not tensors and hasattr(cache, "layers"):
        for layer in cache.layers:
            for attr in ("keys", "values", "key_cache", "value_cache"):
                t = getattr(layer, attr, None)
                if t is not None:
                    tensors.append(t)
    if not tensors and isinstance(cache, (tuple, list)):  # legacy tuple cache
        for layer in cache:
            tensors += list(layer)
    return float(sum(t.numel() * t.element_size() for t in tensors if t is not None))


def measure_model(hf_id: str, spec: ModelSpec, seq_lens=(512, 1024, 2048, 4096),
                  decode_ctx=(0, 2048, 8192), decode_steps: int = 32,
                  dtype: str = "bfloat16") -> dict:
    """Measured prefill / decode / KV size for a real checkpoint."""
    torch = _torch()
    # transformers v5 pulls fused kernels from the hub; several need triton, which
    # has no Windows wheel. Plain SDPA is what we want to measure anyway.
    import os
    os.environ.setdefault("DISABLE_KERNEL_MAPPING", "1")
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(hf_id)
    model = AutoModelForCausalLM.from_pretrained(
        hf_id, dtype=getattr(torch, dtype), device_map="cuda", attn_implementation="sdpa")
    model.eval()
    torch.cuda.synchronize()
    weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

    out: dict = {
        "hf_id": hf_id,
        "config": {"layers": cfg.num_hidden_layers,
                   "kv_heads": getattr(cfg, "num_key_value_heads", cfg.num_attention_heads),
                   "head_dim": getattr(cfg, "head_dim",
                                       cfg.hidden_size // cfg.num_attention_heads),
                   "hidden": cfg.hidden_size},
        "weight_bytes_measured": weight_bytes,
        "weight_bytes_predicted": spec.weight_bytes(),
        "prefill": [], "decode": [],
    }

    with torch.inference_mode():
        # --- prefill: one forward pass over N tokens ------------------------
        for n in seq_lens:
            ids = torch.randint(0, 1000, (1, n), device="cuda")
            try:
                secs = _timed(lambda: model(ids, use_cache=False), warmup=2, iters=5)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                break
            out["prefill"].append({"tokens": n, "ms": round(secs * 1e3, 2),
                                   "tok_per_s": round(n / secs, 1)})

        # --- KV cache size: the central number of this project --------------
        ids = torch.randint(0, 1000, (1, 1024), device="cuda")
        res = model(ids, use_cache=True)
        kv_bytes = _kv_bytes_from_cache(res.past_key_values)
        out["kv_bytes_per_token_measured"] = kv_bytes / 1024
        out["kv_bytes_per_token_predicted"] = spec.kv_bytes_per_token(
            "bf16" if dtype == "bfloat16" else dtype)
        del res
        torch.cuda.empty_cache()

        # --- decode: one token at a time on top of a context -----------------
        for ctx in decode_ctx:
            try:
                ids = torch.randint(0, 1000, (1, max(1, ctx)), device="cuda")
                cache = model(ids, use_cache=True).past_key_values if ctx else None
                step = torch.randint(0, 1000, (1, 1), device="cuda")

                def one_step():
                    model(step, past_key_values=cache, use_cache=True)

                secs = _timed(one_step, warmup=3, iters=decode_steps)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                break
            out["decode"].append({"ctx_tokens": ctx, "tpot_ms": round(secs * 1e3, 3),
                                  "tok_per_s": round(1 / secs, 1)})
            del cache
            torch.cuda.empty_cache()

    out["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    del model
    torch.cuda.empty_cache()
    return out


def run(gpu_key: str = "rtx3090ti", hf_id: str | None = None, model_key: str = "qwen3-8b",
        out_path: Path = CALIBRATION_PATH, prefill_max: int = 4096,
        ctx_max: int = 8192) -> dict:
    """`prefill_max` / `ctx_max` cap the measured sizes.

    A model whose weights nearly fill the card (8B bf16 on 24 GB) needs small caps:
    a long prefill adds logits and activations on top, and once the allocator is
    against the ceiling every step slows to a crawl instead of failing cleanly.
    """
    cal = microbenchmarks(gpu_key)
    payload = asdict(cal)
    spec = MODELS[model_key]

    if hf_id:
        m = measure_model(hf_id, spec,
                          seq_lens=tuple(n for n in (512, 1024, 2048, 4096)
                                         if n <= prefill_max),
                          decode_ctx=tuple(c for c in (0, 2048, 8192) if c <= ctx_max))
        payload["model"] = m
        payload["kv_bytes_per_token_measured"] = m.get("kv_bytes_per_token_measured", 0.0)
        if m["prefill"]:
            # flops_eff that reproduces the measured prefill of the longest sequence
            p = m["prefill"][-1]
            flops = spec.prefill_flops(p["tokens"])
            payload["flops_eff_model"] = round(
                flops / (GPUS[gpu_key].dense_fp16_flops * p["ms"] / 1e3), 4)
            payload["prefill_points"] = json.dumps(m["prefill"])
        if m["decode"]:
            d0 = m["decode"][0]
            read = spec.weight_bytes() + spec.kv_bytes(d0["ctx_tokens"])
            payload["bw_eff_model"] = round(
                read / (GPUS[gpu_key].hbm_bw * d0["tpot_ms"] / 1e3), 4)
            # What the runtime costs beyond the byte floor. HF eager has no CUDA
            # graphs and dispatches every layer from Python, so this is large; it
            # is a property of the runtime, not of the GPU, and is reported apart.
            floor_ms = read / (GPUS[gpu_key].hbm_bw * payload["bw_eff"]) * 1e3
            payload["decode_floor_ms"] = round(floor_ms, 3)
            payload["decode_overhead_ms_hf_eager"] = round(
                max(0.0, d0["tpot_ms"] - floor_ms), 3)
            payload["decode_points"] = json.dumps(m["decode"])

    payload["measured_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load(path: Path = CALIBRATION_PATH) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def demo() -> None:
    """Runs without CUDA: only checks the pure-python pieces."""
    c = Calibration(gpu="rtx3090ti", bw_eff=0.8, flops_eff=0.35)
    assert asdict(c)["bw_eff"] == 0.8
    assert _kv_bytes_from_cache(None) == 0.0
    assert _kv_bytes_from_cache([]) == 0.0
    print("hwbench demo OK (no GPU touched)")


if __name__ == "__main__":
    demo()
