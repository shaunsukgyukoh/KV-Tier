"""Figures. One function per figure, each takes result rows and writes a PNG."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .kvcalc import GiB  # noqa: E402

INK = "#1b1b1b"
SERIES = ["#2f6f8f", "#c0603a", "#6a8d3b", "#8a6aa0", "#a08a3b"]


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, color=INK, fontsize=11, loc="left", pad=10)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(alpha=0.25, linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8)


def _save(fig, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def fig_capacity_vs_hitrate(rows: list[dict], bytes_per_block: float, out: Path,
                            title: str = "KV capacity vs prefix hit rate") -> Path:
    """The headline figure: where the knee is, and whether policy moves it."""
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    pols = [p for p in dict.fromkeys(r["policy"] for r in rows) if p != "infinite"]
    for i, pol in enumerate(pols):
        pts = sorted((r["capacity_blocks"] * bytes_per_block / GiB, r["hit_rate"])
                     for r in rows if r["policy"] == pol and r["capacity_blocks"] > 0)
        ax.plot([x for x, _ in pts], [y * 100 for _, y in pts], marker="o", ms=3.5,
                lw=1.6, color=SERIES[i % len(SERIES)], label=pol)
    inf = next((r for r in rows if r["policy"] == "infinite"), None)
    if inf:
        ax.axhline(inf["hit_rate"] * 100, ls="--", lw=1.1, color=INK,
                   label=f"infinite cache ({inf['hit_rate'] * 100:.1f}%)")
    ax.set_xscale("log")
    _style(ax, title, "GPU KV capacity (GiB, log)", "prefix hit rate (%)")
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, out)


def fig_demand_timeline(samples: list[tuple[float, float]], out: Path,
                        hlines=((24, "RTX 3090 Ti"), (80, "H100 80GB")),
                        title: str = "Concurrent KV demand over time") -> Path:
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.plot([t for t, _ in samples], [b / GiB for _, b in samples], lw=1.4,
            color=SERIES[0])
    for i, (gb, label) in enumerate(hlines):
        ax.axhline(gb, ls="--", lw=1.0, color=SERIES[(i + 1) % len(SERIES)])
        ax.text(0.99, gb, f" {label} ", transform=ax.get_yaxis_transform(),
                ha="right", va="bottom", fontsize=7.5, color=INK)
    _style(ax, title, "time (s)", "KV resident (GiB)")
    return _save(fig, out)


def fig_tier_breakeven(curve: list[tuple[int, float, dict[str, float]]], out: Path,
                       title: str = "Recompute vs restore") -> Path:
    """curve: (tokens, recompute_ms, {tier: restore_ms})."""
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    xs = [t for t, _, _ in curve]
    ax.plot(xs, [r for _, r, _ in curve], lw=1.8, color=INK, label="recompute (prefill)")
    for i, tier in enumerate(curve[0][2]):
        ax.plot(xs, [d[tier] for _, _, d in curve], lw=1.5,
                color=SERIES[i % len(SERIES)], label=f"restore from {tier}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    _style(ax, title, "reusable prefix length (tokens, log)", "time (ms, log)")
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, out)


def fig_ttft_cdf(series: dict[str, list[float]], out: Path, slo_ms: float | None = None,
                 title: str = "Predicted TTFT distribution") -> Path:
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for i, (label, vals) in enumerate(series.items()):
        s = sorted(vals)
        ax.plot(s, [(j + 1) / len(s) * 100 for j in range(len(s))], lw=1.6,
                color=SERIES[i % len(SERIES)], label=label)
    if slo_ms:
        ax.axvline(slo_ms, ls="--", lw=1.1, color=INK)
        ax.text(slo_ms, 5, f" SLO {slo_ms:.0f} ms", fontsize=7.5, color=INK)
    ax.set_xscale("log")
    _style(ax, title, "TTFT (ms, log)", "requests within (%)")
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, out)


def fig_tpot_bandwidth(points: list[tuple[str, float, float]], out: Path,
                       title: str = "Decode is bandwidth bound") -> Path:
    """points: (label, bytes read per step, predicted TPOT ms)."""
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for i, (label, nbytes, tpot) in enumerate(points):
        ax.scatter(nbytes / GiB, tpot, s=34, color=SERIES[i % len(SERIES)], zorder=3)
        ax.annotate(label, (nbytes / GiB, tpot), textcoords="offset points",
                    xytext=(6, 3), fontsize=7.5, color=INK)
    _style(ax, title, "bytes read per decode step (GiB)", "TPOT (ms)")
    return _save(fig, out)


def fig_calibration(prefill: list[tuple[int, float, float, float]],
                    decode: list[tuple[int, float, float]], out: Path,
                    title: str = "Model vs measured hardware") -> Path:
    """prefill: (tokens, assumed_ms, calibrated_ms, measured_ms).
    decode:  (ctx_tokens, byte_floor_ms, measured_ms).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.2))
    xs = [t for t, *_ in prefill]
    ax1.plot(xs, [a for _, a, _, _ in prefill], ls="--", lw=1.4, color=SERIES[1],
             label="assumed (flops_eff 0.35)")
    ax1.plot(xs, [c for _, _, c, _ in prefill], lw=1.6, color=SERIES[0],
             label="calibrated")
    ax1.scatter(xs, [m for *_, m in prefill], s=30, color=INK, zorder=3,
                label="measured")
    ax1.set_xscale("log")
    _style(ax1, "Prefill", "prompt tokens (log)", "ms")
    ax1.legend(frameon=False, fontsize=7.5)

    if decode:
        ctxs = [c for c, _, _ in decode]
        idx = range(len(ctxs))
        ax2.bar([i - 0.2 for i in idx], [f for _, f, _ in decode], width=0.4,
                color=SERIES[0], label="byte floor (bandwidth)")
        ax2.bar([i + 0.2 for i in idx], [m for _, _, m in decode], width=0.4,
                color=SERIES[1], label="measured (HF eager)")
        ax2.set_xticks(list(idx), [f"ctx {c}" for c in ctxs], fontsize=8)
    _style(ax2, "Decode per token", "", "ms")
    ax2.legend(frameon=False, fontsize=7.5)
    fig.suptitle(title, fontsize=11, color=INK, x=0.02, ha="left")
    return _save(fig, out)


def fig_link_chunks(rows: list[dict], out: Path, peak: float | None = None,
                    title: str = "Restore bandwidth vs transfer size (measured)") -> Path:
    """Why KV transfer block size matters: small copies never reach link speed."""
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    xs = [r["chunk_bytes"] / 1024 for r in rows]
    ys = [r["gbps"] for r in rows]
    ax.plot(xs, ys, marker="o", ms=4, lw=1.7, color=SERIES[0])
    if peak:
        ax.axhline(peak, ls="--", lw=1.1, color=INK)
        ax.text(xs[0], peak, f" link peak {peak:.1f} GB/s", fontsize=7.5, va="bottom",
                color=INK)
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, -11),
                    fontsize=7, ha="center", color=INK)
    ax.set_xscale("log")
    _style(ax, title, "transfer size (KiB, log)", "GB/s")
    return _save(fig, out)


def fig_kvexp(rows: list[dict], out: Path,
              title: str = "Measured TTFT by cache tier") -> Path:
    """Measured, not modelled: TTFT p50/p90 and token reuse per configuration."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.2))
    labels = [r["config"] for r in rows]
    idx = range(len(rows))
    ax1.bar([i - 0.2 for i in idx], [r["ttft_p50_ms"] or 0 for r in rows], width=0.4,
            color=SERIES[0], label="p50")
    ax1.bar([i + 0.2 for i in idx], [r["ttft_p90_ms"] or 0 for r in rows], width=0.4,
            color=SERIES[1], label="p90")
    for i, r in zip(idx, rows):
        ax1.annotate(f"{r['ttft_p50_ms']:.0f}", (i - 0.2, r["ttft_p50_ms"] or 0),
                     textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7)
    ax1.set_xticks(list(idx), [l.split(" (")[0] for l in labels], fontsize=7.5,
                   rotation=12, ha="right")
    _style(ax1, "TTFT (measured)", "", "ms")
    ax1.legend(frameon=False, fontsize=7.5)

    ax2.bar(list(idx), [r["token_reuse_rate"] * 100 for r in rows], width=0.5,
            color=SERIES[2])
    for i, r in zip(idx, rows):
        ax2.annotate(f"{r['token_reuse_rate'] * 100:.0f}%", (i, r["token_reuse_rate"] * 100),
                     textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7)
    ax2.set_xticks(list(idx), [l.split(" (")[0] for l in labels], fontsize=7.5,
                   rotation=12, ha="right")
    _style(ax2, "Prompt tokens served from cache", "", "%")
    fig.suptitle(title, fontsize=11, color=INK, x=0.02, ha="left")
    return _save(fig, out)


def fig_kvexp_sweep(payload: dict, out: Path, title: str = "Measured reuse and TTFT vs KV capacity") -> Path:
    """kvexp capacity sweep: x is total KV capacity (GPU + second tier), so a
    tiered point sits at gpu_cache_gib + its tier's capacity."""
    rows = payload["configs"]
    base = next(r for r in rows if r["config"] == "no prefix cache")
    gpu_only = [r for r in rows if r["config"].startswith("GPU only")]
    gpu_x = sorted(payload["sweep_gib"])
    gpu_only = sorted(gpu_only, key=lambda r: float(r["config"].split("(")[1].split()[0]))
    l2 = {"pinned-host": ("+ pinned host", payload.get("host_cache_gib"), SERIES[3]),
          "nvme": ("+ NVMe", payload.get("nvme_cache_gib"), SERIES[1])}
    g = payload["gpu_cache_gib"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.4))
    for ax, key, scale, fmt in ((ax1, "token_reuse_rate", 100, "{:.1f}%"),
                                (ax2, "ttft_p50_ms", 1, "{:.0f}")):
        ys = [r[key] * scale for r in gpu_only]
        ax.plot(gpu_x, ys, "o-", color=SERIES[0], label="GPU only")
        for x, y in zip(gpu_x, ys):
            ax.annotate(fmt.format(y), (x, y), textcoords="offset points", xytext=(0, 6),
                        ha="center", fontsize=7)
        for r in rows:
            if r.get("l2_tier") in l2:
                name, cap, color = l2[r["l2_tier"]]
                x, y = g + cap, r[key] * scale
                ax.plot([x], [y], "s", color=color, label=f"GPU {g:g} GiB {name} {cap:g} GiB")
                below = r["l2_tier"] == "pinned-host"  # sits next to the 16 GiB GPU point
                ax.annotate(fmt.format(y), (x, y), textcoords="offset points",
                            xytext=(8, -12) if below else (0, 6),
                            ha="left" if below else "center", fontsize=7)
        ax.set_xscale("log", base=2)
        ticks = sorted(set(gpu_x) | {g + l2["nvme"][1] for r in rows
                                     if r.get("l2_tier") == "nvme"})
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
    ax2.axhline(base["ttft_p50_ms"], color=INK, linestyle="--", linewidth=0.8,
                label=f"no prefix cache ({base['ttft_p50_ms']:.0f})")
    _style(ax1, "Prompt tokens served from cache", "total KV capacity (GiB, log2)", "%")
    _style(ax2, "TTFT p50 (measured)", "total KV capacity (GiB, log2)", "ms")
    ax1.set_ylim(bottom=0)
    ax2.legend(frameon=False, fontsize=7, loc="lower left")
    fig.suptitle(title, fontsize=10.5, color=INK, x=0.02, ha="left")
    return _save(fig, out)


def fig_vllm_bench(rows: list[dict], out: Path,
                   title: str = "Measured on vLLM") -> Path:
    """Measured serving numbers: TTFT, prefix hit rate, throughput per configuration."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.3))
    labels = [r["tag"].replace("_", "\n") for r in rows]
    idx = range(len(rows))
    ax1.bar([i - 0.2 for i in idx], [r["ttft_p50"] for r in rows], width=0.4,
            color=SERIES[0], label="TTFT p50")
    ax1.bar([i + 0.2 for i in idx], [r["ttft_p99"] for r in rows], width=0.4,
            color=SERIES[1], label="TTFT p99")
    for i, r in zip(idx, rows):
        ax1.annotate(f"{r['ttft_p50']:.0f}", (i - 0.2, r["ttft_p50"]),
                     textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7)
    ax1.set_xticks(list(idx), labels, fontsize=7)
    _style(ax1, "Time to first token (measured)", "", "ms")
    ax1.legend(frameon=False, fontsize=7.5)

    hits = [(r.get("prefix_hit_rate") or 0) * 100 for r in rows]
    ax2.bar([i - 0.2 for i in idx], hits, width=0.4, color=SERIES[2],
            label="prefix hit rate (%)")
    ax2.bar([i + 0.2 for i in idx], [r["request_throughput"] * 10 for r in rows],
            width=0.4, color=SERIES[3], label="throughput (req/s x10)")
    for i, (h, r) in enumerate(zip(hits, rows)):
        ax2.annotate(f"{h:.0f}%" if h else "off", (i - 0.2, h),
                     textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7)
    ax2.set_xticks(list(idx), labels, fontsize=7)
    _style(ax2, "Prefix reuse and throughput", "", "")
    ax2.legend(frameon=False, fontsize=7.5)
    fig.suptitle(title, fontsize=10.5, color=INK, x=0.02, ha="left")
    return _save(fig, out)


def fig_slo_heatmap(grid: list[list[float]], xlabels: list[str], ylabels: list[str],
                    out: Path, title: str = "SLO attainment: tier bandwidth x capacity") -> Path:
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    im = ax.imshow(grid, cmap="BuPu", vmin=0, vmax=1, aspect="auto", origin="lower")
    ax.set_xticks(range(len(xlabels)), xlabels, fontsize=8)
    ax.set_yticks(range(len(ylabels)), ylabels, fontsize=8)
    for y, row in enumerate(grid):
        for x, v in enumerate(row):
            ax.text(x, y, f"{v * 100:.0f}", ha="center", va="center", fontsize=7.5,
                    color=INK if v < 0.6 else "white")
    _style(ax, title + "  (model-predicted)", "second-tier bandwidth", "second-tier capacity")
    fig.colorbar(im, ax=ax, shrink=0.85, label="attainment")
    return _save(fig, out)


def demo() -> None:
    import tempfile
    d = Path(tempfile.mkdtemp())
    rows = [{"policy": "infinite", "capacity_blocks": -1, "hit_rate": 0.9},
            {"policy": "lru", "capacity_blocks": 8, "hit_rate": 0.2},
            {"policy": "lru", "capacity_blocks": 64, "hit_rate": 0.7}]
    assert fig_capacity_vs_hitrate(rows, 72 * 1024**2, d / "a.png").exists()
    assert fig_demand_timeline([(0, 0), (1, 5e9)], d / "b.png").exists()
    assert fig_tier_breakeven([(512, 60, {"dram": 5}), (8192, 900, {"dram": 50})],
                              d / "c.png").exists()
    assert fig_ttft_cdf({"on": [10, 20, 30], "off": [100, 200]}, d / "d.png", 150).exists()
    assert fig_tpot_bandwidth([("8B", 16e9, 16.0)], d / "e.png").exists()
    assert fig_calibration([(512, 64, 90, 73), (1024, 130, 182, 114)],
                           [(0, 4.3, 64.8), (2048, 4.6, 62.1)], d / "g.png").exists()
    assert fig_calibration([(512, 64, 90, 73)], [], d / "h.png").exists()
    assert fig_kvexp([{"config": "no prefix cache", "ttft_p50_ms": 900,
                       "ttft_p90_ms": 1200, "token_reuse_rate": 0.0},
                      {"config": "GPU only (3 GiB)", "ttft_p50_ms": 300,
                       "ttft_p90_ms": 800, "token_reuse_rate": 0.6}],
                     d / "j.png").exists()
    assert fig_kvexp_sweep({"gpu_cache_gib": 2, "sweep_gib": [2, 8], "nvme_cache_gib": 32,
                            "configs": [{"config": "no prefix cache", "ttft_p50_ms": 900,
                                         "token_reuse_rate": 0.0},
                                        {"config": "GPU only (8 GiB)", "ttft_p50_ms": 600,
                                         "token_reuse_rate": 0.2},
                                        {"config": "GPU only (2 GiB)", "ttft_p50_ms": 700,
                                         "token_reuse_rate": 0.1},
                                        {"config": "GPU + NVMe (32 GiB)", "ttft_p50_ms": 500,
                                         "token_reuse_rate": 0.3, "l2_tier": "nvme"}]},
                           d / "l.png").exists()
    assert fig_vllm_bench([{"tag": "prefixOFF", "ttft_p50": 1216, "ttft_p99": 4217,
                            "request_throughput": 2.3, "prefix_hit_rate": None},
                           {"tag": "prefixON", "ttft_p50": 857, "ttft_p99": 4166,
                            "request_throughput": 3.07, "prefix_hit_rate": 0.30}],
                          d / "k.png").exists()
    assert fig_link_chunks([{"chunk_bytes": 65536, "gbps": 1.7},
                            {"chunk_bytes": 2097152, "gbps": 10.8}], d / "i.png",
                           peak=11.7).exists()
    assert fig_slo_heatmap([[0.1, 0.5], [0.6, 0.95]], ["25", "64"], ["8", "64"],
                           d / "f.png").exists()
    print("plots demo OK ->", d)


if __name__ == "__main__":
    demo()
