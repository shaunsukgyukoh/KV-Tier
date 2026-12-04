"""Every module ships a demo() of asserts; pytest runs them plus cross-module checks."""

import json
from pathlib import Path

import pytest

from kvtier import hwbench, kvcalc, kvexp, metrics, plots, replay, sim, tier, traces
from kvtier.cli import build_parser, main

MODULES = [kvcalc, traces, sim, tier, metrics, plots, replay, hwbench, kvexp]


@pytest.mark.parametrize("mod", MODULES, ids=[m.__name__.split(".")[-1] for m in MODULES])
def test_module_demo(mod):
    mod.demo()


def test_kv_bytes_match_published_numbers():
    # 512-token Mooncake block of Qwen3-8B KV = 72 MiB; Llama-3.1-8B 16-token block
    # = 2 MiB, which is why vLLM's larger transfer blocks improved offload throughput.
    assert kvcalc.MODELS["qwen3-8b"].block_bytes(512) == 72 * kvcalc.MiB
    assert kvcalc.MODELS["llama-3.1-8b"].block_bytes(16) == 2 * kvcalc.MiB


def test_fp8_kv_doubles_capacity():
    m = kvcalc.MODELS["qwen3-8b"]
    free = kvcalc.kv_capacity_after_weights(kvcalc.GPUS["rtx3090ti"], m)
    assert abs(m.kv_tokens_for(free, "fp8") - 2 * m.kv_tokens_for(free, "bf16")) <= 1


def test_prefix_contiguity_beats_block_presence():
    """A cached block behind a miss is unreachable: that is the whole point."""
    tr = traces.Trace("t", [traces.Request(0, 1536, 8, (1, 2, 3)),
                            traces.Request(1, 1536, 8, (1, 99, 3))], 512)
    r = sim.simulate(tr, 10**9, "infinite")
    assert r.l1_hit_blocks == 1


def test_partial_block_is_not_reusable():
    """input_len below one block means nothing to reuse, even with a hash id."""
    tr = traces.Trace("t", [traces.Request(0, 511, 4, (7,))] * 2, 512)
    assert sim.simulate(tr, 10**9, "infinite").query_blocks == 0


def test_tiering_recovers_hits_lost_to_eviction():
    tr = traces.synthetic_agents(n_agents=6, turns=8, shared_prefix_blocks=4, seed=1)
    tight = sim.simulate(tr, 4, "lru")
    tiered = sim.simulate(tr, 4, "lru", l2_capacity_blocks=256)
    assert tiered.tiered_hit_rate > tight.hit_rate


def test_reuse_value_never_collapses_vs_lru():
    """It may not always win, but it must not be catastrophically worse."""
    tr = traces.synthetic_agents(n_agents=8, turns=10, shared_prefix_blocks=4, seed=2)
    for cap in (4, 8, 16, 32):
        lru = sim.simulate(tr, cap, "lru").hit_rate
        rv = sim.simulate(tr, cap, "reuse-value").hit_rate
        assert rv >= lru - 0.05, (cap, lru, rv)


def test_restore_beats_recompute_for_any_full_block():
    m, g = kvcalc.MODELS["qwen3-8b"], kvcalc.GPUS["rtx3090ti"]
    for key in ("dram-pcie4", "cxl-pool", "nvme"):
        assert tier.breakeven_tokens(m, g, key) < 512


def test_slower_link_needs_longer_prefix():
    m, g = kvcalc.MODELS["qwen3-8b"], kvcalc.GPUS["rtx3090ti"]
    be = [tier.breakeven_tokens(m, g, k) for k in ("hbm4-assumed", "dram-pcie4", "nvme")]
    assert be == sorted(be)


def test_t4_has_no_flash_attention_flag():
    """The harness must know why T4 prefill is slow before anyone benchmarks it."""
    assert kvcalc.GPUS["t4"].flash_attention is False
    assert kvcalc.GPUS["rtx3090ti"].flash_attention is True


def test_cli_offline_eval_on_synthetic(tmp_path, monkeypatch):
    """The eval path must run with no network and no GPU."""
    monkeypatch.setattr("kvtier.cli.PREFIX_TRACES", ())
    monkeypatch.setattr("kvtier.cli.RESULTS", tmp_path / "results")
    monkeypatch.setattr("kvtier.cli.FIGURES", tmp_path / "figures")
    assert main(["eval", "--limit", "200", "--sample-ms", "20000"]) == 0
    summary = json.loads((tmp_path / "results" / "summary.json").read_text())
    assert summary["kv_bytes_per_token"] == 147456
    assert summary["slo"] and summary["knee"]
    assert len(list((tmp_path / "figures").glob("*.png"))) >= 5
    assert "Evaluation results" in (tmp_path / "results" / "EVAL.md").read_text()


def test_calibration_round_trip():
    """A measurement file must override the assumed scalars, model fit winning."""
    payload = {"bw_eff": 0.5, "flops_eff": 0.2, "bw_eff_model": 0.44,
               "flops_eff_model": 0.11, "link_gbps": 12.5, "link_fixed_ms": 0.9,
               "measured_at": "t", "gpu_name_measured": "X"}
    cal = tier.Calibration.from_measurement(payload)
    # prefill takes the model-level fit; decode keeps the microbenchmark bandwidth,
    # so framework overhead never masquerades as memory bandwidth
    assert (cal.bw_eff, cal.flops_eff) == (0.5, 0.11) and "measured" in cal.source
    assert cal.decode_overhead_ms == 0.0
    assert tier.Calibration.from_measurement(payload, 57.0).decode_overhead_ms == 57.0
    tiers = tier.tiers_from_measurement(payload)
    assert tiers["dram-pcie4"].bw == 12.5e9 and tiers["dram-pcie4"].fixed_ms == 0.9
    assert tiers["cxl-pool"] is tier.TIERS["cxl-pool"]  # untouched rows stay


def test_measured_calibration_is_used_when_present():
    """If results/calibration.json exists, the committed eval must have used it."""
    root = Path(__file__).resolve().parent.parent
    cal_p, sum_p = root / "results" / "calibration.json", root / "results" / "summary.json"
    if not (cal_p.exists() and sum_p.exists()):
        pytest.skip("no measurement on this machine")
    s = json.loads(sum_p.read_text(encoding="utf-8"))
    assert s.get("calibration", {}).get("source", "").startswith("measured"), \
        "run `python -m kvtier.cli eval --calibrated` after calibrating"


def test_measured_kvexp_shape():
    """The real-tensor experiment must report every configuration it claims."""
    root = Path(__file__).resolve().parent.parent
    for name in ("kvexp.json", "kvexp_agents.json"):
        p = root / "results" / name
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        cfgs = {c["config"]: c for c in d["configs"]}
        assert any("no prefix cache" in c for c in cfgs), name
        assert any("GPU only" in c for c in cfgs), name
        assert any("pinned host" in c for c in cfgs), name
        for c in d["configs"]:
            assert c["requests"] > 0 and c["ttft_p50_ms"] > 0, (name, c["config"])
        # the baseline must not be reusing anything
        base = next(c for k, c in cfgs.items() if "no prefix cache" in k)
        assert base["token_reuse_rate"] == 0.0 and base["gpu_hit_rate"] == 0.0


def test_eval_default_reproduces_committed_results():
    """The documented command must regenerate what is in the repo.

    Found on a Mac: `eval --calibrated` defaulted to 3000 requests while the
    committed results (and every doc) used 4000, so following the README gave
    numbers that silently disagreed with the repo.
    """
    p = Path(__file__).resolve().parent.parent / "results" / "summary.json"
    if not p.exists():
        pytest.skip("run `python -m kvtier.cli eval` first")
    committed = json.loads(p.read_text(encoding="utf-8"))["limit"]
    assert build_parser().parse_args(["eval"]).limit == committed


def test_results_are_committed_and_fresh():
    """Guard against a report quoting numbers nobody can regenerate."""
    p = Path(__file__).resolve().parent.parent / "results" / "summary.json"
    if not p.exists():
        pytest.skip("run `python -m kvtier.cli eval` first")
    s = json.loads(p.read_text(encoding="utf-8"))
    assert s["kv_bytes_per_token"] == 147456
    assert s["envelope"]["kv_tokens"] > 0
