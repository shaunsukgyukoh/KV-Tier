"""Trace loaders. Every workload becomes the same `Request` record.

Mooncake FAST'25 is the only public trace with prefix structure (512-token block
hashes), so it is the primary source; Azure/BurstGPT give arrival + length only.
"""

from __future__ import annotations

import csv
import gzip
import json
import random
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

MOONCAKE_BASE = ("https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/"
                 "FAST25-release/traces/")
SOURCES = {
    "mooncake-conversation": MOONCAKE_BASE + "conversation_trace.jsonl",
    "mooncake-toolagent": MOONCAKE_BASE + "toolagent_trace.jsonl",
    "mooncake-synthetic": MOONCAKE_BASE + "synthetic_trace.jsonl",
    # Azure LLM inference 2023 (Splitwise, ISCA'24)
    "azure-code": ("https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/"
                   "data/AzureLLMInferenceTrace_code.csv"),
    "azure-conv": ("https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/"
                   "data/AzureLLMInferenceTrace_conv.csv"),
}

MOONCAKE_BLOCK = 512  # tokens per hash_id in the Mooncake trace


@dataclass
class Request:
    ts_ms: int
    input_len: int
    output_len: int
    hash_ids: tuple[int, ...] = ()
    kind: str = ""

    @property
    def total_len(self) -> int:
        return self.input_len + self.output_len


@dataclass
class Trace:
    name: str
    requests: list[Request]
    block_size: int = MOONCAKE_BLOCK
    has_prefix: bool = False
    notes: str = ""

    def __len__(self) -> int:
        return len(self.requests)

    def scaled(self, factor: float, block_size: int | None = None) -> "Trace":
        """Shrink lengths to fit a single consumer GPU, keeping prefix structure.

        hash_ids are kept 1:1 (sharing structure preserved); the block size they
        represent shrinks, which is why `block_size` moves with the factor.
        """
        reqs = [Request(r.ts_ms, max(1, int(r.input_len * factor)),
                        max(1, int(r.output_len * factor)), r.hash_ids, r.kind)
                for r in self.requests]
        bs = block_size or max(1, int(self.block_size * factor))
        return Trace(f"{self.name}@x{factor:g}", reqs, bs, self.has_prefix,
                     f"scaled from {self.name} by {factor:g}")

    def stats(self) -> dict:
        n = len(self.requests) or 1
        inp = sorted(r.input_len for r in self.requests)
        out = sorted(r.output_len for r in self.requests)
        dur = (self.requests[-1].ts_ms - self.requests[0].ts_ms) / 1000 if len(self) > 1 else 0
        blocks = sum(len(r.hash_ids) for r in self.requests)
        uniq = len({h for r in self.requests for h in r.hash_ids})
        return {
            "trace": self.name,
            "requests": len(self.requests),
            "duration_s": round(dur, 1),
            "qps": round(len(self.requests) / dur, 2) if dur else None,
            "input_mean": round(sum(inp) / n, 1),
            "input_p50": _pct(inp, 50), "input_p99": _pct(inp, 99),
            "output_mean": round(sum(out) / n, 1),
            "output_p50": _pct(out, 50), "output_p99": _pct(out, 99),
            "blocks": blocks,
            "unique_blocks": uniq,
            # upper bound on prefix reuse: fraction of block refs that are repeats
            "block_reuse_frac": round(1 - uniq / blocks, 4) if blocks else 0.0,
        }


def _pct(sorted_vals: list[int], p: float) -> int:
    if not sorted_vals:
        return 0
    k = min(len(sorted_vals) - 1, int(round((p / 100) * (len(sorted_vals) - 1))))
    return sorted_vals[k]


def fetch(name: str, data_dir: Path = DATA_DIR, force: bool = False) -> Path:
    """Download a trace once into data/ and return the local path."""
    if name not in SOURCES:
        raise KeyError(f"unknown trace {name!r}; known: {sorted(SOURCES)}")
    url = SOURCES[name]
    data_dir.mkdir(parents=True, exist_ok=True)
    dst = data_dir / f"{name}{Path(url).suffix}"
    if dst.exists() and not force:
        return dst
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(dst)
    return dst


def _open(path: Path):
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else \
        open(path, "rt", encoding="utf-8")


def load_mooncake(path: Path, name: str = "", limit: int | None = None) -> Trace:
    reqs: list[Request] = []
    with _open(Path(path)) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            reqs.append(Request(
                ts_ms=int(d.get("timestamp", 0)),
                input_len=int(d.get("input_length", 0)),
                output_len=int(d.get("output_length", 0)),
                hash_ids=tuple(d.get("hash_ids", ())),
            ))
            if limit and len(reqs) >= limit:
                break
    reqs.sort(key=lambda r: r.ts_ms)
    return Trace(name or Path(path).stem, reqs, MOONCAKE_BLOCK, has_prefix=True)


def load_azure(path: Path, name: str = "", limit: int | None = None) -> Trace:
    """Azure LLM inference trace: TIMESTAMP, ContextTokens, GeneratedTokens."""
    reqs: list[Request] = []
    t0 = None
    with _open(Path(path)) as f:
        for row in csv.DictReader(f):
            ts = _parse_ts(row.get("TIMESTAMP") or row.get("timestamp") or "")
            t0 = ts if t0 is None else t0
            reqs.append(Request(
                ts_ms=int((ts - t0) * 1000),
                input_len=int(float(row.get("ContextTokens", 0) or 0)),
                output_len=int(float(row.get("GeneratedTokens", 0) or 0)),
            ))
            if limit and len(reqs) >= limit:
                break
    reqs.sort(key=lambda r: r.ts_ms)
    return Trace(name or Path(path).stem, reqs, has_prefix=False,
                 notes="no prefix info: arrival + lengths only")


def load_burstgpt(path: Path, name: str = "", limit: int | None = None) -> Trace:
    """BurstGPT CSV: Timestamp(s), Model, Request tokens, Response tokens, ..."""
    reqs: list[Request] = []
    with _open(Path(path)) as f:
        for row in csv.DictReader(f):
            reqs.append(Request(
                ts_ms=int(float(row["Timestamp"]) * 1000),
                input_len=int(float(row["Request tokens"])),
                output_len=int(float(row["Response tokens"])),
                kind=row.get("Model", ""),
            ))
            if limit and len(reqs) >= limit:
                break
    reqs.sort(key=lambda r: r.ts_ms)
    return Trace(name or Path(path).stem, reqs, has_prefix=False,
                 notes="no prefix info: arrival + lengths only")


def load(path: str | Path, limit: int | None = None) -> Trace:
    """Dispatch on file shape, not on a flag the caller has to remember."""
    p = Path(path)
    if ".jsonl" in p.name:
        return load_mooncake(p, limit=limit)
    with _open(p) as f:
        header = f.readline()
    if "Request tokens" in header:
        return load_burstgpt(p, limit=limit)
    if "ContextTokens" in header:
        return load_azure(p, limit=limit)
    raise ValueError(f"unrecognised trace format: {p}")


def _parse_ts(s: str) -> float:
    s = s.strip()
    try:
        return float(s)
    except ValueError:
        from datetime import datetime
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def synthetic_agents(n_agents: int = 8, turns: int = 10, shared_prefix_blocks: int = 4,
                     per_turn_blocks: int = 1, output_len: int = 128,
                     block_size: int = 512, qps: float = 2.0, seed: int = 0) -> Trace:
    """Multi-agent workload: one shared system prompt + per-session growing history.

    This is the controlled stand-in for "N agents share a system prompt and tool
    definitions", which is what the real agentic traces look like.
    """
    rng = random.Random(seed)
    shared = tuple(range(shared_prefix_blocks))
    nxt = shared_prefix_blocks
    reqs: list[Request] = []
    t = 0.0
    sessions: dict[int, list[int]] = {a: [] for a in range(n_agents)}
    for _turn in range(turns):
        for a in range(n_agents):
            new = [nxt + i for i in range(per_turn_blocks)]
            nxt += per_turn_blocks
            sessions[a].extend(new)
            ids = shared + tuple(sessions[a])
            t += rng.expovariate(qps) * 1000
            reqs.append(Request(int(t), len(ids) * block_size, output_len, ids,
                                kind=f"agent{a}"))
    reqs.sort(key=lambda r: r.ts_ms)
    return Trace(f"synthetic-agents(n={n_agents},turns={turns})", reqs, block_size,
                 has_prefix=True, notes="generated, not measured")


def to_prompt_tokens(req: Request, block_size: int, vocab: int = 30000) -> list[int]:
    """Deterministic token ids per hash_id, so prefix sharing survives replay."""
    toks: list[int] = []
    for h in req.hash_ids:
        rng = random.Random(h)
        toks.extend(rng.randrange(vocab) for _ in range(block_size))
    if not req.hash_ids:
        rng = random.Random(req.input_len)
        toks = [rng.randrange(vocab) for _ in range(req.input_len)]
    return toks[: max(1, req.input_len)]


def demo() -> None:
    tr = synthetic_agents(n_agents=4, turns=5, shared_prefix_blocks=3)
    assert len(tr) == 20
    s = tr.stats()
    assert s["unique_blocks"] == 3 + 4 * 5, s
    assert s["block_reuse_frac"] > 0.5, s
    # every request carries the shared prefix
    assert all(r.hash_ids[:3] == (0, 1, 2) for r in tr.requests)
    # replay prompts must share the same leading tokens iff they share hash_ids
    a, b = tr.requests[0], tr.requests[1]
    assert to_prompt_tokens(a, 512)[:1536] == to_prompt_tokens(b, 512)[:1536]
    sc = tr.scaled(0.25)
    assert sc.block_size == 128 and sc.requests[0].input_len == a.input_len // 4
    print("traces demo OK", s)


if __name__ == "__main__":
    demo()
