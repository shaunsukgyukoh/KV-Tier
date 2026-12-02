"""Interviewer demo: one command, no GPU, under a minute.

    python demo/run_demo.py          # full (downloads a real trace if missing)
    python demo/run_demo.py --fast   # synthetic workload only, no network

It walks the four claims of the project in order, printing the number that backs
each one, and ends by writing the figures it just justified.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kvtier import hwbench, plots, sim, tier, traces  # noqa: E402
from kvtier.kvcalc import GPUS, GiB, MODELS, fmt_bytes, kv_capacity_after_weights  # noqa: E402

OUT = ROOT / "figures" / "demo"


def rule(title: str) -> None:
    print(f"\n{'-' * 72}\n{title}\n{'-' * 72}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="synthetic only, no download")
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--gpu", default="rtx3090ti")
    args = ap.parse_args()
    t0 = time.perf_counter()

    model, gpu = MODELS[args.model], GPUS[args.gpu]
    OUT.mkdir(parents=True, exist_ok=True)

    cal = tier.Calibration()
    payload = hwbench.load()
    if payload:  # a measurement from this machine beats the assumed constants
        cal = tier.Calibration.from_measurement(payload)
        tier.TIERS.update(tier.tiers_from_measurement(payload))
        print(f"calibrated on real hardware: {payload['gpu_name_measured']}, "
              f"read {payload['read_gbps']} GB/s, GEMM {payload['gemm_tflops']} TFLOPS, "
              f"link {payload['link_gbps']} GB/s")

    # 1 ---------------------------------------------------------------------
    rule("1. How much KV fits on this GPU at all?")
    free = kv_capacity_after_weights(gpu, model)
    tokens = model.kv_tokens_for(free)
    print(f"  {model.name}: {model.kv_bytes_per_token() / 1024:.0f} KiB per token "
          f"(2 x {model.layers} layers x {model.kv_heads} KV heads x {model.head_dim} dim x 2 B)")
    print(f"  GQA already saves {model.gqa_saving():.0f}x vs multi-head attention")
    print(f"  {gpu.name}: {fmt_bytes(gpu.vram_bytes)} - weights {fmt_bytes(model.weight_bytes())}"
          f" - overhead = {fmt_bytes(free)} for KV")
    print(f"  => {tokens:,} tokens of KV, i.e. {tokens // 512} Mooncake blocks of 512 tokens")
    floor = tier.tpot_ms(model, gpu, 0, cal=cal)
    print(f"  => decode floor {floor:.1f} ms/token ({1000 / floor:.0f} tok/s) "
          f"before any KV is read")
    if payload and payload.get("decode_overhead_ms_hf_eager"):
        print(f"  => measured on this machine: {payload['model']['decode'][0]['tpot_ms']:.0f} "
              f"ms/token with HF eager, i.e. {payload['decode_overhead_ms_hf_eager']:.0f} ms "
              f"of runtime overhead above the byte floor")

    # 2 ---------------------------------------------------------------------
    rule("2. How much of a real workload could be reused?")
    if args.fast:
        tr = traces.synthetic_agents(n_agents=16, turns=24, shared_prefix_blocks=6)
    else:
        try:
            tr = traces.load(traces.fetch("mooncake-conversation"), limit=args.limit)
            tr.name = "mooncake-conversation"
        except Exception as exc:
            print(f"  (download failed: {exc}; falling back to synthetic)")
            tr = traces.synthetic_agents(n_agents=16, turns=24, shared_prefix_blocks=6)
    s = tr.stats()
    print(f"  trace: {s['trace']} | {s['requests']} requests | input p50 {s['input_p50']} tok")
    print(f"  block references {s['blocks']:,}, unique {s['unique_blocks']:,} "
          f"=> {s['block_reuse_frac'] * 100:.1f}% are repeats")
    inf = sim.simulate(tr, 10**9, "infinite")
    print(f"  with an infinite cache the reachable prefix hit rate is "
          f"{inf.hit_rate * 100:.1f}% (prefix-contiguous, block granular)")

    # 3 ---------------------------------------------------------------------
    rule("3. What does the real GPU capacity actually buy?")
    gpu_blocks = max(1, tokens // tr.block_size)
    caps = [int(2**i) for i in range(2, 17)]
    rows = sim.capacity_sweep(tr, caps, ("lru", "reuse-value"))
    real = sim.simulate(tr, gpu_blocks, "lru")
    print(f"  {gpu_blocks} blocks ({fmt_bytes(gpu_blocks * model.block_bytes(tr.block_size))}) "
          f"-> {real.hit_rate * 100:.2f}% hit rate")
    best = max(((r["hit_rate"] - next(x["hit_rate"] for x in rows
                                      if x["policy"] == "lru"
                                      and x["capacity_blocks"] == r["capacity_blocks"]),
                r["capacity_blocks"]) for r in rows if r["policy"] == "reuse-value"))
    print(f"  reuse-value vs LRU at equal capacity: best +{best[0] * 100:.1f} pp "
          f"at {best[1]} blocks")
    plots.fig_capacity_vs_hitrate(rows, model.block_bytes(tr.block_size),
                                  OUT / "demo_capacity_hitrate.png",
                                  f"{tr.name}: capacity vs prefix hit rate")

    # 4 ---------------------------------------------------------------------
    rule("4. Does a second memory tier pay for itself?")
    be = tier.breakeven_tokens(model, gpu, "dram-pcie4", cal)
    rec = tier.prefill_ms(model, gpu, 8192, cal)
    res = tier.TIERS["dram-pcie4"].restore_ms(model.kv_bytes(8192))
    print(f"  recompute an 8K prefix: {rec:.0f} ms   |   restore its KV from "
          f"{tier.TIERS['dram-pcie4'].name}: {res:.0f} ms")
    print(f"  break-even prefix length: {be} token(s) -> any full block is worth restoring")
    scen = {}
    for label, l2, tkey in (("GPU only", 0, "dram-pcie4"),
                            ("GPU + host DRAM (8x)", gpu_blocks * 8, "dram-pcie4"),
                            ("GPU + CXL pool (64x)", gpu_blocks * 64, "cxl-pool")):
        r = sim.simulate(tr, gpu_blocks, "lru", l2_capacity_blocks=l2, keep_per_request=True)
        ttfts = tier.predict_trace(model, gpu, r.per_request, tr.block_size, tkey, cal)
        tpots = [tier.tpot_ms(model, gpu, q.input_len, cal=cal)
                 for q in tr.requests[:len(ttfts)]]
        a = tier.slo_attainment(ttfts, tpots, 2000, 50)
        scen[label] = ttfts
        print(f"  {label:<22} tiered hit {r.tiered_hit_rate * 100:5.2f}%  "
              f"TTFT p50 {sorted(ttfts)[len(ttfts) // 2]:7.0f} ms  "
              f"SLO attainment {a['attainment'] * 100:5.1f}%   [model-predicted]")
    plots.fig_ttft_cdf(scen, OUT / "demo_ttft_cdf.png", 2000,
                       f"{tr.name}: predicted TTFT by tier configuration")

    rule("Takeaway")
    print("  Capacity sets the hit rate; the hit rate sets TTFT; bandwidth sets the TPOT floor.")
    print("  On one 24 GB GPU the binding constraint is capacity, not link bandwidth —")
    print("  which is the case for pooled second-tier memory.")
    print(f"\n  figures -> {OUT}")
    print(f"KV-Tier demo complete in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
