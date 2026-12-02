"""vLLM /metrics scraping + serving metric definitions (TTFT, TPOT, ITL, goodput)."""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass, field

COUNTERS = (
    "vllm:prefix_cache_queries",
    "vllm:prefix_cache_hits",
    "vllm:external_prefix_cache_queries",
    "vllm:external_prefix_cache_hits",
    "vllm:num_preemptions",
    "vllm:gpu_cache_usage_perc",
)


def parse_prometheus(text: str) -> dict[str, float]:
    """Sum each metric family across label sets. `_total` suffix is optional."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name, _, rest = line.partition("{")
        if rest:
            name_part = name
            value = rest.rsplit("}", 1)[-1]
        else:
            name_part, _, value = line.partition(" ")
        key = name_part.strip().removesuffix("_total")
        try:
            out[key] = out.get(key, 0.0) + float(value.strip().split()[0])
        except (ValueError, IndexError):
            continue
    return out


def scrape(base_url: str = "http://127.0.0.1:8000") -> dict[str, float]:
    with urllib.request.urlopen(base_url.rstrip("/") + "/metrics", timeout=10) as r:
        return parse_prometheus(r.read().decode("utf-8", "replace"))


def hit_rate_delta(before: dict[str, float], after: dict[str, float],
                   prefix: str = "vllm:prefix_cache") -> float | None:
    """Token-level prefix hit rate for the window between two scrapes."""
    q = after.get(f"{prefix}_queries", 0) - before.get(f"{prefix}_queries", 0)
    h = after.get(f"{prefix}_hits", 0) - before.get(f"{prefix}_hits", 0)
    return round(h / q, 4) if q > 0 else None


@dataclass
class RequestRecord:
    """One replayed request. All times in ms, relative to send."""
    ttft: float
    e2el: float
    output_tokens: int
    input_tokens: int
    itls: list[float] = field(default_factory=list)
    error: str = ""

    @property
    def tpot(self) -> float:
        """Mean time per output token *after* the first one."""
        n = self.output_tokens - 1
        return (self.e2el - self.ttft) / n if n > 0 else 0.0


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = min(len(s) - 1, int(round((p / 100) * (len(s) - 1))))
    return round(s[k], 2)


def summarize(records: list[RequestRecord], duration_s: float,
              ttft_slo_ms: float | None = None, tpot_slo_ms: float | None = None,
              e2el_slo_ms: float | None = None) -> dict:
    ok = [r for r in records if not r.error]
    ttfts = [r.ttft for r in ok]
    tpots = [r.tpot for r in ok]
    out_tok = sum(r.output_tokens for r in ok)
    row = {
        "requests": len(records),
        "failed": len(records) - len(ok),
        "duration_s": round(duration_s, 2),
        "request_throughput": round(len(ok) / duration_s, 3) if duration_s else 0,
        "output_tok_per_s": round(out_tok / duration_s, 2) if duration_s else 0,
        "ttft_p50": pct(ttfts, 50), "ttft_p90": pct(ttfts, 90), "ttft_p99": pct(ttfts, 99),
        "tpot_p50": pct(tpots, 50), "tpot_p99": pct(tpots, 99),
        "e2el_p50": pct([r.e2el for r in ok], 50),
        "e2el_p99": pct([r.e2el for r in ok], 99),
    }
    if ttft_slo_ms or tpot_slo_ms or e2el_slo_ms:
        good = sum(1 for r in ok
                   if (ttft_slo_ms is None or r.ttft <= ttft_slo_ms)
                   and (tpot_slo_ms is None or r.tpot <= tpot_slo_ms)
                   and (e2el_slo_ms is None or r.e2el <= e2el_slo_ms))
        row["goodput_req_per_s"] = round(good / duration_s, 3) if duration_s else 0
        row["slo_attainment"] = round(good / len(records), 4) if records else 0
    return row


def demo() -> None:
    text = """# HELP vllm:prefix_cache_queries
vllm:prefix_cache_queries_total{model_name="x"} 1000.0
vllm:prefix_cache_hits_total{model_name="x"} 700.0
vllm:gpu_cache_usage_perc{model_name="x"} 0.91
"""
    m = parse_prometheus(text)
    assert m["vllm:prefix_cache_queries"] == 1000 and m["vllm:prefix_cache_hits"] == 700
    assert hit_rate_delta({}, m) == 0.7
    assert hit_rate_delta(m, m) is None  # no queries in window -> undefined, not 0

    recs = [RequestRecord(ttft=100, e2el=1100, output_tokens=101, input_tokens=10),
            RequestRecord(ttft=900, e2el=2000, output_tokens=101, input_tokens=10)]
    assert recs[0].tpot == 10.0
    s = summarize(recs, 2.0, ttft_slo_ms=500, tpot_slo_ms=20)
    assert s["slo_attainment"] == 0.5 and s["ttft_p99"] == 900, s
    print("metrics demo OK", s)


if __name__ == "__main__":
    demo()
