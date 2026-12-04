"""Single entrypoint. `python -m kvtier.cli eval` reproduces every offline result.

Offline (no GPU):  fetch, stats, sweep, demand, tier, eval
Online  (vLLM up): bench
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import sim, tier, traces  # `plots` is imported lazily: bench must not need matplotlib
from .kvcalc import GPUS, GiB, MODELS, fmt_bytes, kv_capacity_after_weights

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

PREFIX_TRACES = ("mooncake-conversation", "mooncake-toolagent")


def _write(name: str, obj) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    p = RESULTS / name
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    return p


def _load(name: str, limit: int | None) -> traces.Trace:
    if name == "synthetic-agents":
        return traces.synthetic_agents(n_agents=16, turns=24, shared_prefix_blocks=6)
    tr = traces.load(traces.fetch(name), limit=limit)
    tr.name = name
    return tr


def cmd_fetch(args) -> int:
    for name in args.traces:
        print(f"{name} -> {traces.fetch(name)}")
    return 0


def cmd_stats(args) -> int:
    rows = [_load(n, args.limit).stats() for n in args.traces]
    print(json.dumps(rows, indent=2))
    _write("trace_stats.json", rows)
    return 0


def cmd_sweep(args) -> int:
    from . import plots
    model = MODELS[args.model]
    tr = _load(args.trace, args.limit)
    caps = [int(2**i) for i in range(args.min_exp, args.max_exp + 1)]
    rows = sim.capacity_sweep(tr, caps, ("lru", "reuse-value"), args.l2_blocks)
    for r in rows:
        r["trace"] = tr.name
        r["capacity_gib"] = (round(r["capacity_blocks"] * model.block_bytes(tr.block_size)
                                   / GiB, 3) if r["capacity_blocks"] > 0 else None)
    print(json.dumps(rows, indent=2))
    _write(f"sweep_{tr.name}.json", rows)
    plots.fig_capacity_vs_hitrate(rows, model.block_bytes(tr.block_size),
                                  FIGURES / f"capacity_hitrate_{tr.name}.png",
                                  f"{tr.name}: KV capacity vs prefix hit rate "
                                  f"({model.name}, {tr.block_size}-token blocks)")
    return 0


def cmd_demand(args) -> int:
    from . import plots
    model = MODELS[args.model]
    tr = _load(args.trace, args.limit)
    s = sim.concurrent_kv_demand(tr, model.kv_bytes_per_token(), args.tpot_ms,
                                 args.sample_ms)
    vals = sorted(b for _, b in s)
    out = {"trace": tr.name, "model": model.name,
           "p50_gib": round(vals[len(vals) // 2] / GiB, 2),
           "p99_gib": round(vals[int(0.99 * (len(vals) - 1))] / GiB, 2),
           "max_gib": round(vals[-1] / GiB, 2)}
    print(json.dumps(out, indent=2))
    _write(f"demand_{tr.name}.json", out)
    plots.fig_demand_timeline(s, FIGURES / f"demand_{tr.name}.png",
                              title=f"{tr.name}: concurrent KV demand ({model.name})")
    return 0


def cmd_tier(args) -> int:
    from . import plots
    model, gpu = MODELS[args.model], GPUS[args.gpu]
    keys = ["dram-pcie4", "cxl-pool", "nvme"]
    curve = [(t, tier.prefill_ms(model, gpu, t),
              {k: tier.TIERS[k].restore_ms(model.kv_bytes(t)) for k in keys})
             for t in (256, 512, 1024, 2048, 4096, 8192, 16384, 32768)]
    be = {k: tier.breakeven_tokens(model, gpu, k) for k in keys}
    print(json.dumps({"breakeven_tokens": be}, indent=2))
    _write("tier_breakeven.json", {"model": model.name, "gpu": gpu.name,
                                   "breakeven_tokens": be})
    plots.fig_tier_breakeven(curve, FIGURES / "tier_breakeven.png",
                             f"{model.name} on {gpu.name}: recompute vs restore")
    return 0


def cmd_eval(args) -> int:
    """Everything the report claims, in one run, no GPU required."""
    from . import plots
    model, gpu = MODELS[args.model], GPUS[args.gpu]
    bpt = model.kv_bytes_per_token()
    cal = tier.Calibration()
    if getattr(args, "calibrated", False):
        from . import hwbench
        payload = hwbench.load()
        if payload is None:
            print("no results/calibration.json — run `kvtier calibrate` first",
                  file=sys.stderr)
            return 2
        cal = tier.Calibration.from_measurement(payload)
        tier.TIERS.update(tier.tiers_from_measurement(payload))
        print(f"using {cal.source}: flops_eff={cal.flops_eff}, bw_eff={cal.bw_eff}")
    summary: dict = {"model": model.name, "gpu": gpu.name,
                     "kv_bytes_per_token": bpt, "limit": args.limit,
                     "calibration": cal.as_row()}
    FIGURES.mkdir(parents=True, exist_ok=True)

    # --- hardware envelope ----------------------------------------------------
    free = kv_capacity_after_weights(gpu, model)
    summary["envelope"] = {
        "weights": fmt_bytes(model.weight_bytes()),
        "kv_room": fmt_bytes(free),
        "kv_tokens": model.kv_tokens_for(free),
        "tpot_floor_ms": round(tier.tpot_ms(model, gpu, 0, cal=cal), 2),
        "ridge_flop_per_byte": round(gpu.ridge_point()),
    }

    # --- E1: workload characterisation ---------------------------------------
    names = list(PREFIX_TRACES) + ["synthetic-agents"]
    loaded = {}
    stats = []
    for n in names:
        try:
            loaded[n] = _load(n, args.limit)
            stats.append(loaded[n].stats())
        except Exception as exc:
            stats.append({"trace": n, "error": f"{type(exc).__name__}: {exc}"})
    summary["trace_stats"] = stats
    _write("trace_stats.json", stats)

    # --- E2: capacity sweep per trace ----------------------------------------
    caps = [int(2**i) for i in range(2, 18)]  # 4 blocks (0.3 GiB) .. 131072 (9 TiB)
    sweeps: dict[str, list[dict]] = {}
    for n, tr in loaded.items():
        rows = sim.capacity_sweep(tr, caps, ("lru", "reuse-value"))
        for r in rows:
            r["capacity_gib"] = (round(r["capacity_blocks"] * model.block_bytes(tr.block_size)
                                       / GiB, 3) if r["capacity_blocks"] > 0 else None)
        sweeps[n] = rows
        plots.fig_capacity_vs_hitrate(rows, model.block_bytes(tr.block_size),
                                      FIGURES / f"capacity_hitrate_{n}.png",
                                      f"{n}: KV capacity vs prefix hit rate")
    _write("capacity_sweep.json", sweeps)
    summary["knee"] = {n: _knee(rows, model, loaded[n].block_size)
                       for n, rows in sweeps.items()}
    summary["policy_gain"] = {n: _policy_gain(rows) for n, rows in sweeps.items()}

    # --- E3: concurrent demand ------------------------------------------------
    demand = {}
    for n, tr in loaded.items():
        s = sim.concurrent_kv_demand(tr, bpt, args.tpot_ms, args.sample_ms)
        if not s:
            continue
        vals = sorted(b for _, b in s)
        demand[n] = {"p50_gib": round(vals[len(vals) // 2] / GiB, 2),
                     "p99_gib": round(vals[int(0.99 * (len(vals) - 1))] / GiB, 2),
                     "max_gib": round(vals[-1] / GiB, 2)}
        plots.fig_demand_timeline(s, FIGURES / f"demand_{n}.png",
                                  title=f"{n}: concurrent KV demand ({model.name})")
    summary["demand_gib"] = demand
    _write("demand.json", demand)

    # --- E4: recompute vs restore + break-even -------------------------------
    keys = ["dram-pcie4", "cxl-pool", "nvme"]
    curve = [(t, tier.prefill_ms(model, gpu, t, cal),
              {k: tier.TIERS[k].restore_ms(model.kv_bytes(t)) for k in keys})
             for t in (256, 512, 1024, 2048, 4096, 8192, 16384, 32768)]
    summary["breakeven_tokens"] = {k: tier.breakeven_tokens(model, gpu, k, cal)
                                   for k in keys}
    plots.fig_tier_breakeven(curve, FIGURES / "tier_breakeven.png",
                             f"{model.name} on {gpu.name}: recompute vs restore")

    # --- E5: decode bandwidth points -----------------------------------------
    pts = []
    for mk in ("llama-3.2-1b", "qwen3-1.7b", "qwen3-4b", "qwen3-8b"):
        m = MODELS[mk]
        nb = m.weight_bytes() + m.kv_bytes(8192)
        pts.append((f"{mk} @8k", nb, tier.tpot_ms(m, gpu, 8192, cal=cal)))
    plots.fig_tpot_bandwidth(pts, FIGURES / "tpot_bandwidth.png",
                             f"Decode is bandwidth bound ({gpu.name}, model-predicted)")
    summary["tpot_points"] = [{"case": c, "bytes_per_step": b, "tpot_ms": round(t, 2)}
                              for c, b, t in pts]

    # --- E6: TTFT / SLO what-if ----------------------------------------------
    pick = next((n for n in PREFIX_TRACES if n in loaded), next(iter(loaded)))
    tr = loaded[pick]
    gpu_blocks = max(1, model.kv_tokens_for(free) // tr.block_size)
    series, attain = {}, {}
    scenarios = {
        "no prefix cache": (0, 0),
        f"GPU only ({gpu_blocks} blocks)": (gpu_blocks, 0),
        "GPU + host DRAM": (gpu_blocks, gpu_blocks * 8),
        "GPU + CXL pool": (gpu_blocks, gpu_blocks * 64),
    }
    for label, (l1, l2) in scenarios.items():
        r = sim.simulate(tr, l1 if l1 else 0, "lru" if l1 else "lru",
                         l2_capacity_blocks=l2, keep_per_request=True)
        l2_tier = "cxl-pool" if "CXL" in label else "dram-pcie4"
        ttfts = tier.predict_trace(model, gpu, r.per_request, tr.block_size, l2_tier, cal)
        series[label] = ttfts
        tpots = [tier.tpot_ms(model, gpu, tr.requests[i].input_len, cal=cal)
                 for i in range(len(ttfts))]
        attain[label] = tier.slo_attainment(ttfts, tpots, args.ttft_slo, args.tpot_slo) | {
            "hit_rate": round(r.hit_rate, 4), "tiered_hit_rate": round(r.tiered_hit_rate, 4),
            "ttft_p50_ms": round(sorted(ttfts)[len(ttfts) // 2], 1) if ttfts else None,
        }
    plots.fig_ttft_cdf(series, FIGURES / "ttft_cdf.png", args.ttft_slo,
                       f"{pick}: predicted TTFT by tier configuration (model-predicted)")
    summary["slo"] = attain
    _write("slo_whatif.json", attain)

    # --- E6b: bandwidth x capacity heatmap ------------------------------------
    bw_opts = [("PCIe4 25 GB/s", "dram-pcie4"), ("CXL 64 GB/s", "cxl-pool"),
               ("HBM4 10 TB/s", "hbm4-assumed")]
    cap_mult = [1, 4, 16, 64]
    grid = []
    for mult in cap_mult:
        row = []
        for _, tkey in bw_opts:
            r = sim.simulate(tr, gpu_blocks, "lru",
                             l2_capacity_blocks=gpu_blocks * mult, keep_per_request=True)
            ttfts = tier.predict_trace(model, gpu, r.per_request, tr.block_size, tkey, cal)
            tpots = [tier.tpot_ms(model, gpu, q.input_len, cal=cal)
                     for q in tr.requests[:len(ttfts)]]
            row.append(tier.slo_attainment(ttfts, tpots, args.ttft_slo,
                                           args.tpot_slo)["attainment"])
        grid.append(row)
    plots.fig_slo_heatmap(grid, [b for b, _ in bw_opts],
                          [f"{m}x GPU KV" for m in cap_mult],
                          FIGURES / "slo_heatmap.png")
    summary["slo_grid"] = {"bandwidth": [b for b, _ in bw_opts],
                           "capacity_mult": cap_mult, "attainment": grid}

    _write("summary.json", summary)
    (RESULTS / "EVAL.md").write_text(_render_eval_md(summary), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("envelope", "knee", "policy_gain",
                                              "demand_gib", "breakeven_tokens")},
                     indent=2))
    print(f"\nwrote {RESULTS / 'summary.json'}, {RESULTS / 'EVAL.md'} and "
          f"{len(list(FIGURES.glob('*.png')))} figures")
    return 0


def _knee(rows: list[dict], model, block_size: int) -> dict:
    """Smallest capacity reaching 90% of the infinite-cache hit rate (LRU)."""
    inf = next((r["hit_rate"] for r in rows if r["policy"] == "infinite"), 0)
    target = 0.9 * inf
    cand = sorted((r for r in rows if r["policy"] == "lru" and r["hit_rate"] >= target),
                  key=lambda r: r["capacity_blocks"])
    if not cand or inf == 0:
        return {"infinite_hit_rate": round(inf, 4), "knee_blocks": None}
    return {"infinite_hit_rate": round(inf, 4), "knee_blocks": cand[0]["capacity_blocks"],
            "knee_gib": round(cand[0]["capacity_blocks"] * model.block_bytes(block_size)
                              / GiB, 3),
            "knee_hit_rate": cand[0]["hit_rate"]}


def _policy_gain(rows: list[dict]) -> dict:
    """Best hit-rate advantage of reuse-value over LRU at equal capacity."""
    lru = {r["capacity_blocks"]: r["hit_rate"] for r in rows if r["policy"] == "lru"}
    best = {"capacity_blocks": None, "delta_pp": 0.0}
    for r in rows:
        if r["policy"] != "reuse-value" or r["capacity_blocks"] not in lru:
            continue
        d = (r["hit_rate"] - lru[r["capacity_blocks"]]) * 100
        if d > best["delta_pp"]:
            best = {"capacity_blocks": r["capacity_blocks"], "delta_pp": round(d, 2),
                    "lru": lru[r["capacity_blocks"]], "reuse_value": r["hit_rate"]}
    return best


def _render_eval_md(s: dict) -> str:
    cal = s.get("calibration", {})
    measured = str(cal.get("source", "")).startswith("measured")
    L = [f"# Evaluation results ({s['model']} on {s['gpu']})", "",
         "Generated by `python -m kvtier.cli eval"
         + (" --calibrated`." if measured else "`."), ""]
    if measured:
        L += [f"Timing model **calibrated on real hardware** ({cal['source']}): "
              f"`flops_eff={cal['flops_eff']}` from a measured prefill, "
              f"`bw_eff={cal['bw_eff']}` from measured device read bandwidth.",
              "Cache hit rates are simulated; times derived from them are still "
              "model-predicted, now on measured constants. See `results/calibration.json`.", ""]
    else:
        L += ["Simulator + analytic model only; `flops_eff`/`bw_eff` are assumed, so every",
              "row with a time in it is model-predicted. Run `kvtier calibrate` to replace them.", ""]
    L += ["## Hardware envelope", ""]
    for k, v in s["envelope"].items():
        L.append(f"- `{k}`: {v}")
    L += ["", "## Workload characterisation", "",
          "| trace | requests | input p50 | output p50 | blocks | unique | reuse frac |",
          "|---|---|---|---|---|---|---|"]
    for t in s["trace_stats"]:
        if "error" in t:
            L.append(f"| {t['trace']} | load failed: {t['error']} | | | | | |")
            continue
        L.append(f"| {t['trace']} | {t['requests']} | {t['input_p50']} | "
                 f"{t['output_p50']} | {t['blocks']} | {t['unique_blocks']} | "
                 f"{t['block_reuse_frac']} |")
    L += ["", "## Capacity knee (90% of infinite-cache hit rate)", "",
          "| trace | infinite hit | knee blocks | knee GiB |", "|---|---|---|---|"]
    for n, k in s["knee"].items():
        L.append(f"| {n} | {k['infinite_hit_rate']} | {k.get('knee_blocks')} | "
                 f"{k.get('knee_gib')} |")
    L += ["", "## reuse-value vs LRU at equal capacity", ""]
    for n, g in s["policy_gain"].items():
        L.append(f"- {n}: best +{g['delta_pp']} pp at {g['capacity_blocks']} blocks")
    L += ["", "## Concurrent KV demand (GiB)", "", "| trace | p50 | p99 | max |",
          "|---|---|---|---|"]
    for n, d in s["demand_gib"].items():
        L.append(f"| {n} | {d['p50_gib']} | {d['p99_gib']} | {d['max_gib']} |")
    L += ["", "## Restore-vs-recompute break-even (tokens)", ""]
    for k, v in s["breakeven_tokens"].items():
        L.append(f"- {k}: {v} tokens")
    L += ["", "## SLO attainment by tier configuration (model-predicted)", "",
          "| configuration | GPU hit | tiered hit | TTFT p50 ms | attainment |",
          "|---|---|---|---|---|"]
    for n, a in s["slo"].items():
        L.append(f"| {n} | {a['hit_rate']} | {a['tiered_hit_rate']} | "
                 f"{a['ttft_p50_ms']} | {a['attainment']} |")
    return "\n".join(L) + "\n"


def cmd_calibrate(args) -> int:
    """Measure the GPU, then report how wrong the assumed model was."""
    from . import plots
    from . import hwbench
    model, gpu = MODELS[args.model], GPUS[args.gpu]
    payload = hwbench.run(args.gpu, args.hf, args.model, RESULTS / args.out,
                          args.prefill_max, args.ctx_max)
    # A non-default --out (e.g. calibration_orin.json) must not overwrite the
    # committed figures/report of the active calibration: suffix them instead.
    tag = "" if args.out == "calibration.json" else "_" + Path(args.out).stem.replace(
        "calibration_", "")

    print(f"\nGPU: {payload['gpu_name_measured']}  ({payload['host']})")
    print(f"  read bandwidth   {payload['read_gbps']:>8.1f} GB/s   "
          f"(spec {gpu.hbm_bw / 1e9:.0f})  -> bw_eff    {payload['bw_eff']}")
    print(f"  copy bandwidth   {payload['copy_gbps']:>8.1f} GB/s")
    print(f"  dense FP16 GEMM  {payload['gemm_tflops']:>8.1f} TFLOPS "
          f"(spec {gpu.dense_fp16_flops / 1e12:.0f})  -> flops_eff {payload['flops_eff']}")
    print(f"  host->device     {payload['link_gbps']:>8.2f} GB/s   "
          f"fixed {payload['link_fixed_ms']} ms/call")

    chunks = json.loads(payload.get("notes") or "{}").get("pcie_by_chunk")
    if chunks:
        print("\n  transfer size -> achieved bandwidth (this is why KV block size matters)")
        for r in chunks:
            print(f"    {r['chunk_bytes'] / 1024:>9.0f} KiB  {r['gbps']:>6.2f} GB/s"
                  f"  ({r['gbps'] / payload['link_gbps'] * 100:>3.0f}% of peak)")
        plots.fig_link_chunks(chunks, FIGURES / f"link_chunks{tag}.png", payload["link_gbps"],
                              f"KV restore bandwidth vs transfer size "
                              f"({payload['gpu_name_measured']}, measured)")

    rows = []
    m = payload.get("model")
    if m:
        pred_w, meas_w = m["weight_bytes_predicted"], m["weight_bytes_measured"]
        rows.append(("weights (GiB)", pred_w / GiB, meas_w / GiB))
        rows.append(("KV bytes/token", m["kv_bytes_per_token_predicted"],
                     m["kv_bytes_per_token_measured"]))
        cal = tier.Calibration()
        for p in m["prefill"]:
            rows.append((f"prefill {p['tokens']} tok (ms)",
                         tier.prefill_ms(model, gpu, p["tokens"], cal), p["ms"]))
        for d in m["decode"]:
            rows.append((f"TPOT @ctx {d['ctx_tokens']} (ms)",
                         tier.tpot_ms(model, gpu, d["ctx_tokens"], cal=cal), d["tpot_ms"]))
        print(f"\n  {'quantity':<26}{'assumed model':>14}{'measured':>12}{'error':>10}")
        for name, pred, meas in rows:
            err = (pred - meas) / meas * 100 if meas else 0.0
            print(f"  {name:<26}{pred:>14.2f}{meas:>12.2f}{err:>9.0f}%")
        print(f"\n  fitted from the real model: flops_eff={payload.get('flops_eff_model')}")
        if payload.get("decode_overhead_ms_hf_eager"):
            print(f"  decode byte floor {payload['decode_floor_ms']} ms/token, measured "
                  f"{m['decode'][0]['tpot_ms']} ms  ->  HF-eager runtime overhead "
                  f"{payload['decode_overhead_ms_hf_eager']} ms/token")
            print("  (runtime cost, not a GPU limit: an optimised server with CUDA "
                  "graphs removes most of it)")

    if m and m["prefill"]:
        fitted = tier.Calibration.from_measurement(payload)
        assumed = tier.Calibration()
        prefill_pts = [(p["tokens"], tier.prefill_ms(model, gpu, p["tokens"], assumed),
                        tier.prefill_ms(model, gpu, p["tokens"], fitted), p["ms"])
                       for p in m["prefill"]]
        decode_pts = [(d["ctx_tokens"],
                       tier.tpot_ms(model, gpu, d["ctx_tokens"], cal=fitted),
                       d["tpot_ms"]) for d in m["decode"]]
        plots.fig_calibration(prefill_pts, decode_pts,
                              FIGURES / f"calibration{tag}.png",
                              f"{args.hf} on {payload['gpu_name_measured']}: "
                              f"model vs measured")
        print(f"  figure -> {FIGURES / f'calibration{tag}.png'}")

    _write(f"calibration_report{tag}.json", {"payload_path": f"results/{args.out}",
                                       "comparison": [{"quantity": n, "assumed": p,
                                                       "measured": q} for n, p, q in rows]})
    print(f"\nwrote {RESULTS / args.out}" + ("  —  now run: python -m kvtier.cli "
          "eval --calibrated" if args.out == "calibration.json" else
          "  (not the active calibration; copy over calibration.json to use it)"))
    return 0


def cmd_kvexp(args) -> int:
    """Measure prefix reuse and host offload on real KV tensors (needs CUDA)."""
    from . import plots
    from . import kvexp
    spec = MODELS[args.model]
    tr = _load(args.trace, args.limit * 4)
    if args.scale != 1.0:
        tr = tr.scaled(args.scale, block_size=args.block)
    print(f"{spec.name} on {args.hf} | trace {tr.name} | block {args.block} tokens "
          f"({spec.block_bytes(args.block) / (1024 ** 2):.0f} MiB of KV each)")
    payload = kvexp.run(args.hf, spec, tr, args.block, args.limit, args.gpu_gib,
                        args.host_gib, out_path=RESULTS / args.out,
                        max_tokens=args.max_tokens, l2=args.l2,
                        disk_dir=Path(args.disk_dir) if args.disk_dir else None,
                        sweep_gib=tuple(float(x) for x in args.sweep.split(",") if x),
                        nvme_gib=args.nvme_gib)

    rows = payload["configs"]
    base = next((r for r in rows if r["config"] == "no prefix cache"), rows[0])
    for r in rows[1:]:
        if base["ttft_p50_ms"] and r["ttft_p50_ms"]:
            r["ttft_p50_speedup_vs_no_cache"] = round(base["ttft_p50_ms"] / r["ttft_p50_ms"], 2)
    _write(args.out, payload)
    fig = FIGURES / f"{Path(args.out).stem}_measured.png"
    plots.fig_kvexp(rows, fig,
                    f"{spec.name} on {args.hf.split('/')[-1]}, {tr.name}: "
                    f"measured TTFT by cache tier")
    if len(payload.get("sweep_gib", [])) > 1:
        sfig = FIGURES / f"{Path(args.out).stem}_capacity.png"
        plots.fig_kvexp_sweep(payload, sfig, f"{spec.name} on {args.hf.split('/')[-1]}, "
                              f"{tr.name}: measured reuse and TTFT vs KV capacity")
        print(f"wrote {sfig}")
    print(f"\nwrote {RESULTS / args.out} and {fig}")
    for r in rows[1:]:
        if "ttft_p50_speedup_vs_no_cache" in r:
            print(f"  {r['config']}: TTFT p50 x{r['ttft_p50_speedup_vs_no_cache']} faster "
                  f"than no cache")
    return 0


def cmd_benchsum(args) -> int:
    """Aggregate results/bench.jsonl (real vLLM runs) into a table and a figure."""
    from . import plots
    src = RESULTS / "bench.jsonl"
    if not src.exists():
        print("no results/bench.jsonl — run `kvtier bench` against a server first",
              file=sys.stderr)
        return 2
    rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line]
    keep = [r for r in rows if not r["tag"].startswith(("warmup", "smoke", "diag"))]
    # last run wins if a tag was measured more than once
    by_tag = {r["tag"]: r for r in keep}
    order = [t for t in args.order.split(",") if t in by_tag] or sorted(by_tag)
    table = [by_tag[t] for t in order]

    print(f"{'configuration':<26}{'TTFT p50':>10}{'p99':>10}{'TPOT p50':>10}"
          f"{'req/s':>8}{'hit':>8}{'SLO':>8}")
    for r in table:
        hit = "-" if r.get("prefix_hit_rate") is None else f"{r['prefix_hit_rate'] * 100:.1f}%"
        print(f"{r['tag']:<26}{r['ttft_p50']:>10.0f}{r['ttft_p99']:>10.0f}"
              f"{r['tpot_p50']:>10.1f}{r['request_throughput']:>8.2f}{hit:>8}"
              f"{r['slo_attainment'] * 100:>7.1f}%")
    _write("vllm_summary.json", {"source": "results/bench.jsonl", "configs": table})
    plots.fig_vllm_bench(table, FIGURES / "vllm_bench.png",
                         args.title or "vLLM 0.31 on RTX 3090 Ti (WSL2), Qwen3-8B: measured")
    print(f"\nwrote {RESULTS / 'vllm_summary.json'} and {FIGURES / 'vllm_bench.png'}")
    return 0


def cmd_bench(args) -> int:
    """Replay a trace against a running vLLM server (needs GPU + `requests`)."""
    from . import metrics, replay
    tr = _load(args.trace, args.limit)
    if args.scale != 1.0:
        tr = tr.scaled(args.scale)
    before = {}
    try:
        before = metrics.scrape(args.base_url)
    except Exception as exc:
        print(f"warn: /metrics unreachable ({exc})", file=sys.stderr)
    recs, dur = replay.replay(tr, args.base_url, args.model_id, args.speedup,
                              args.limit, args.concurrency, args.max_output)
    row = metrics.summarize(recs, dur, args.ttft_slo, args.tpot_slo)
    try:
        row["prefix_hit_rate"] = metrics.hit_rate_delta(before, metrics.scrape(args.base_url))
    except Exception:
        pass
    row |= {"trace": tr.name, "scale": args.scale, "tag": args.tag}
    print(json.dumps(row, indent=2))
    out = RESULTS / "bench.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kvtier", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="download traces into data/")
    f.add_argument("traces", nargs="*", default=list(PREFIX_TRACES))
    f.set_defaults(func=cmd_fetch)

    st = sub.add_parser("stats", help="per-trace length and reuse statistics")
    st.add_argument("traces", nargs="*", default=list(PREFIX_TRACES))
    st.add_argument("--limit", type=int, default=None)
    st.set_defaults(func=cmd_stats)

    sw = sub.add_parser("sweep", help="capacity vs prefix hit rate")
    sw.add_argument("--trace", default="mooncake-conversation")
    sw.add_argument("--model", default="qwen3-8b", choices=sorted(MODELS))
    sw.add_argument("--limit", type=int, default=4000)
    sw.add_argument("--min-exp", type=int, default=2)
    sw.add_argument("--max-exp", type=int, default=14)
    sw.add_argument("--l2-blocks", type=int, default=0)
    sw.set_defaults(func=cmd_sweep)

    de = sub.add_parser("demand", help="concurrent KV demand over time")
    de.add_argument("--trace", default="mooncake-conversation")
    de.add_argument("--model", default="qwen3-8b", choices=sorted(MODELS))
    de.add_argument("--limit", type=int, default=4000)
    de.add_argument("--tpot-ms", type=float, default=20.0)
    de.add_argument("--sample-ms", type=int, default=5000)
    de.set_defaults(func=cmd_demand)

    ti = sub.add_parser("tier", help="recompute vs restore break-even")
    ti.add_argument("--model", default="qwen3-8b", choices=sorted(MODELS))
    ti.add_argument("--gpu", default="rtx3090ti", choices=sorted(GPUS))
    ti.set_defaults(func=cmd_tier)

    ev = sub.add_parser("eval", help="run the whole offline evaluation")
    ev.add_argument("--model", default="qwen3-8b", choices=sorted(MODELS))
    ev.add_argument("--gpu", default="rtx3090ti", choices=sorted(GPUS))
    # 4000, not 3000: the committed results/ were generated with 4000 and every doc
    # says 4000, so a lower default made the README's own command produce numbers
    # that did not match the repo. test_eval_default_reproduces_committed_results
    # pins this to whatever the committed summary.json was built with.
    ev.add_argument("--limit", type=int, default=4000, help="requests per trace")
    ev.add_argument("--tpot-ms", type=float, default=20.0)
    ev.add_argument("--sample-ms", type=int, default=5000)
    ev.add_argument("--ttft-slo", type=float, default=2000.0)
    ev.add_argument("--tpot-slo", type=float, default=50.0)
    ev.add_argument("--calibrated", action="store_true",
                    help="use measured scalars from results/calibration.json")
    ev.set_defaults(func=cmd_eval)

    ca = sub.add_parser("calibrate", help="measure this GPU and fit the model (needs CUDA)")
    ca.add_argument("--gpu", default="rtx3090ti", choices=sorted(GPUS))
    ca.add_argument("--model", default="qwen3-8b", choices=sorted(MODELS))
    ca.add_argument("--hf", default=None,
                    help="HF checkpoint to measure, e.g. Qwen/Qwen3-1.7B")
    ca.add_argument("--prefill-max", type=int, default=4096,
                    help="largest prefill length to measure (lower it when the "
                         "weights nearly fill the card)")
    ca.add_argument("--ctx-max", type=int, default=8192,
                    help="largest decode context to measure")
    ca.add_argument("--out", default="calibration.json",
                    help="file under results/ to write (use a second name to keep "
                         "an extra model's measurement without refitting the model)")
    ca.set_defaults(func=cmd_calibrate)

    kx = sub.add_parser("kvexp", help="measure prefix reuse / offload on real KV tensors")
    kx.add_argument("--hf", default="Qwen/Qwen3-8B")
    kx.add_argument("--model", default="qwen3-8b", choices=sorted(MODELS))
    kx.add_argument("--trace", default="mooncake-toolagent")
    kx.add_argument("--scale", type=float, default=1.0)
    kx.add_argument("--block", type=int, default=256, help="tokens per cache block")
    kx.add_argument("--limit", type=int, default=60, help="requests per configuration")
    kx.add_argument("--max-tokens", type=int, default=4096,
                    help="cap on prompt tokens per request (24 GB cannot prefill a "
                         "100K-token request from this trace)")
    kx.add_argument("--gpu-gib", type=float, default=3.0)
    kx.add_argument("--host-gib", type=float, default=12.0,
                    help="second-tier capacity (pinned host or NVMe)")
    kx.add_argument("--l2", default="host", choices=("host", "nvme", "both"),
                    help="second tier: pinned host memory, files on NVMe, or both")
    kx.add_argument("--nvme-gib", type=float, default=None,
                    help="NVMe tier capacity when it differs from --host-gib (it does not "
                         "use the unified pool, so it can exceed it)")
    kx.add_argument("--disk-dir", default="",
                    help="spill directory for --l2 nvme (default data/kvspill)")
    kx.add_argument("--sweep", default="",
                    help="extra GPU-only capacities in GiB, e.g. 2,8,16,32")
    kx.add_argument("--out", default="kvexp.json")
    kx.set_defaults(func=cmd_kvexp)

    bs = sub.add_parser("benchsum", help="summarise measured vLLM runs")
    bs.add_argument("--order", default="kv3GiB_prefixOFF,kv3GiB_prefixON,kv1.5GiB_prefixON")
    bs.add_argument("--title", default="")
    bs.set_defaults(func=cmd_benchsum)

    be = sub.add_parser("bench", help="replay against a running vLLM server")
    be.add_argument("--trace", default="synthetic-agents")
    be.add_argument("--base-url", default="http://127.0.0.1:8000")
    be.add_argument("--model-id", default="Qwen/Qwen3-8B")
    be.add_argument("--model", default="qwen3-8b", choices=sorted(MODELS))
    be.add_argument("--limit", type=int, default=200)
    be.add_argument("--scale", type=float, default=1.0)
    be.add_argument("--speedup", type=float, default=1.0)
    be.add_argument("--concurrency", type=int, default=32)
    be.add_argument("--max-output", type=int, default=64)
    be.add_argument("--ttft-slo", type=float, default=2000.0)
    be.add_argument("--tpot-slo", type=float, default=50.0)
    be.add_argument("--tag", default="")
    be.set_defaults(func=cmd_bench)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
