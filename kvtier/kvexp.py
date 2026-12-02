"""Mechanism-level KV tiering experiment on real tensors (needs CUDA).

    python -m kvtier.cli kvexp --hf Qwen/Qwen3-8B --model qwen3-8b

What the simulator asserts, this measures for real:

  * prefix reuse actually skips prefill  -> measured TTFT with and without a hit
  * a capacity-limited GPU cache evicts  -> measured hit rate at a given GiB
  * a host tier restores over PCIe       -> measured restore ms for real KV bytes

It is a serving engine stripped to the one mechanism under study: a two-tier,
block-granular, prefix-contiguous KV cache around a plain HF forward pass. No
scheduler, no batching, no CUDA graphs — so TTFT here is "prefill + restore",
which is exactly the quantity tier.py models.
"""

from __future__ import annotations

import gc
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from .kvcalc import GiB, ModelSpec
from .traces import Trace, to_prompt_tokens


@dataclass
class Entry:
    """One cached prefix: the block-hash tuple that identifies it + its KV."""
    key: tuple[int, ...]
    tokens: int
    layers: list                      # [(k, v)] per layer, on gpu or pinned host
    on_gpu: bool
    nbytes: int
    last_used: int = 0


@dataclass
class ExpResult:
    config: str
    requests: int = 0
    gpu_hits: int = 0
    host_hits: int = 0
    misses: int = 0
    reused_tokens: int = 0
    computed_tokens: int = 0
    ttfts: list[float] = field(default_factory=list)
    ttfts_hit: list[float] = field(default_factory=list)
    ttfts_miss: list[float] = field(default_factory=list)
    reused_on_hit: list[int] = field(default_factory=list)
    restore_ms: list[float] = field(default_factory=list)
    evictions: int = 0
    offloads: int = 0

    def as_row(self) -> dict:
        n = max(1, self.requests)
        tot = max(1, self.reused_tokens + self.computed_tokens)
        s = sorted(self.ttfts)
        return {
            "config": self.config,
            "requests": self.requests,
            "gpu_hit_rate": round(self.gpu_hits / n, 4),
            "host_hit_rate": round(self.host_hits / n, 4),
            "token_reuse_rate": round(self.reused_tokens / tot, 4),
            "ttft_p50_ms": round(s[len(s) // 2], 1) if s else None,
            "ttft_p90_ms": round(s[int(0.9 * (len(s) - 1))], 1) if s else None,
            "ttft_mean_ms": round(sum(s) / len(s), 1) if s else None,
            "restore_mean_ms": (round(sum(self.restore_ms) / len(self.restore_ms), 2)
                                if self.restore_ms else None),
            # the median hides the effect when reuse is concentrated in a subset
            "ttft_hit_mean_ms": (round(sum(self.ttfts_hit) / len(self.ttfts_hit), 1)
                                 if self.ttfts_hit else None),
            "ttft_miss_mean_ms": (round(sum(self.ttfts_miss) / len(self.ttfts_miss), 1)
                                  if self.ttfts_miss else None),
            "reused_tokens_mean_on_hit": (round(sum(self.reused_on_hit)
                                                / len(self.reused_on_hit))
                                          if self.reused_on_hit else None),
            "evictions": self.evictions,
            "offloads": self.offloads,
        }


class TieredKV:
    """GPU tier + optional pinned-host tier, both capped in tokens, LRU eviction."""

    def __init__(self, gpu_tokens: int, host_tokens: int, bytes_per_token: float, torch):
        self.gpu_tokens = gpu_tokens
        self.host_tokens = host_tokens
        self.bpt = bytes_per_token
        self.torch = torch
        self.entries: list[Entry] = []
        self.clock = 0
        self.evictions = 0
        self.offloads = 0

    # -- lookup -----------------------------------------------------------
    def best_prefix(self, key: tuple[int, ...]) -> Entry | None:
        """Longest cached prefix of `key`. Prefix contiguity, enforced by tuple slicing."""
        best = None
        for e in self.entries:
            if len(e.key) <= len(key) and key[:len(e.key)] == e.key:
                if best is None or len(e.key) > len(best.key):
                    best = e
        return best

    def _used(self, on_gpu: bool) -> int:
        return sum(e.tokens for e in self.entries if e.on_gpu == on_gpu)

    # -- admission --------------------------------------------------------
    def put(self, key: tuple[int, ...], tokens: int, layers: list) -> None:
        if tokens <= 0 or tokens > self.gpu_tokens:
            return
        self.entries = [e for e in self.entries if e.key != key]
        while self._used(True) + tokens > self.gpu_tokens:
            if not self._evict_gpu():
                return
        self.clock += 1
        self.entries.append(Entry(key, tokens, layers, True,
                                  int(tokens * self.bpt), self.clock))

    def _evict_gpu(self) -> bool:
        gpu = [e for e in self.entries if e.on_gpu]
        if not gpu:
            return False
        victim = min(gpu, key=lambda e: e.last_used)
        self.entries.remove(victim)
        self.evictions += 1
        if self.host_tokens > 0:
            while self._used(False) + victim.tokens > self.host_tokens:
                host = [e for e in self.entries if not e.on_gpu]
                if not host:
                    break
                self.entries.remove(min(host, key=lambda e: e.last_used))
            # real D2H copy into pinned memory: this is the offload path
            victim.layers = [(k.to("cpu", non_blocking=False).pin_memory(),
                              v.to("cpu", non_blocking=False).pin_memory())
                             for k, v in victim.layers]
            victim.on_gpu = False
            self.entries.append(victim)
            self.offloads += 1
        else:
            victim.layers = []
        del victim
        self.torch.cuda.empty_cache()
        return True

    # -- restore ----------------------------------------------------------
    def materialise(self, entry: Entry) -> tuple[list, float]:
        """Clone the entry's KV onto the GPU. Returns (layers, restore_ms)."""
        torch = self.torch
        self.clock += 1
        entry.last_used = self.clock
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if entry.on_gpu:
            layers = [(k.clone(), v.clone()) for k, v in entry.layers]
        else:
            layers = [(k.to("cuda", non_blocking=True), v.to("cuda", non_blocking=True))
                      for k, v in entry.layers]
        torch.cuda.synchronize()
        return layers, (time.perf_counter() - t0) * 1e3


def _clone_prefix(cache, upto: int, torch) -> list:
    """Per-layer (k, v) copies of the first `upto` positions of a live cache."""
    out = []
    for layer in cache.layers:
        k = getattr(layer, "keys", None)
        v = getattr(layer, "values", None)
        if k is None or v is None:
            return []
        out.append((k[:, :, :upto, :].clone(), v[:, :, :upto, :].clone()))
    return out


def run_config(model, tokenizer_vocab: int, spec: ModelSpec, trace: Trace, torch,
               config: str, gpu_tokens: int, host_tokens: int, block: int,
               limit: int, max_tokens: int = 4096) -> ExpResult:
    from transformers import DynamicCache

    res = ExpResult(config)
    store = TieredKV(gpu_tokens, host_tokens, spec.kv_bytes_per_token(), torch)
    use_cache_tier = gpu_tokens > 0
    max_blocks = max(1, max_tokens // block)

    with torch.inference_mode():
        for req in trace.requests[:limit]:
            blocks = min(req.input_len // block, max_blocks)
            if blocks < 1:
                continue
            key = tuple(req.hash_ids[:blocks])
            if not key:
                continue
            toks = to_prompt_tokens(req, block, tokenizer_vocab)[:blocks * block]
            ids = torch.tensor([toks], device="cuda")

            restore_ms, prefix_tokens, cache = 0.0, 0, None
            hit = store.best_prefix(key) if use_cache_tier else None
            if hit is not None and len(hit.key) == len(key):
                hit = hit if len(hit.key) < len(key) else hit  # full hit still needs 1 token
            if hit is not None:
                layers, restore_ms = store.materialise(hit)
                prefix_tokens = min(hit.tokens, len(toks) - 1)
                if prefix_tokens > 0:
                    cache = DynamicCache(ddp_cache_data=[
                        (k[:, :, :prefix_tokens, :], v[:, :, :prefix_tokens, :])
                        for k, v in layers])
                    res.gpu_hits += hit.on_gpu
                    res.host_hits += (not hit.on_gpu)
                    res.restore_ms.append(restore_ms)
                else:
                    cache = None
            if cache is None:
                res.misses += 1
                prefix_tokens = 0

            suffix = ids[:, prefix_tokens:]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            try:
                out = model(suffix, past_key_values=cache if prefix_tokens else None,
                            use_cache=use_cache_tier)
            except torch.cuda.OutOfMemoryError:
                del cache
                gc.collect()
                torch.cuda.empty_cache()
                continue
            torch.cuda.synchronize()
            ttft = restore_ms + (time.perf_counter() - t0) * 1e3

            res.requests += 1
            res.ttfts.append(ttft)
            if prefix_tokens:
                res.ttfts_hit.append(ttft)
                res.reused_on_hit.append(prefix_tokens)
            else:
                res.ttfts_miss.append(ttft)
            res.reused_tokens += prefix_tokens
            res.computed_tokens += suffix.shape[1]

            if use_cache_tier:
                full = _clone_prefix(out.past_key_values, len(toks), torch)
                if full:
                    store.put(key, len(toks), full)
            del out, cache

    res.evictions, res.offloads = store.evictions, store.offloads
    store.entries.clear()
    gc.collect()
    torch.cuda.empty_cache()
    return res


def run(hf_id: str, spec: ModelSpec, trace: Trace, block: int = 256, limit: int = 60,
        gpu_gib: float = 3.0, host_gib: float = 12.0, dtype: str = "bfloat16",
        out_path: Path | None = None, max_tokens: int = 4096) -> dict:
    import torch
    os.environ.setdefault("DISABLE_KERNEL_MAPPING", "1")
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        hf_id, dtype=getattr(torch, dtype), device_map="cuda", attn_implementation="sdpa")
    model.eval()
    bpt = spec.kv_bytes_per_token("bf16" if dtype == "bfloat16" else dtype)
    gpu_tokens = int(gpu_gib * GiB // bpt)
    host_tokens = int(host_gib * GiB // bpt)

    configs = [
        ("no prefix cache", 0, 0),
        (f"GPU only ({gpu_gib:g} GiB)", gpu_tokens, 0),
        (f"GPU + pinned host ({host_gib:g} GiB)", gpu_tokens, host_tokens),
    ]
    rows = []
    for name, g, h in configs:
        r = run_config(model, 30000, spec, trace, torch, name, g, h, block, limit,
                       max_tokens)
        rows.append(r.as_row() | {"gpu_tokens": g, "host_tokens": h})
        print(f"  {name:<30} {rows[-1]['ttft_p50_ms']:>8} ms p50  "
              f"reuse {rows[-1]['token_reuse_rate'] * 100:>5.1f}%  "
              f"gpu hit {rows[-1]['gpu_hit_rate'] * 100:>5.1f}%  "
              f"host hit {rows[-1]['host_hit_rate'] * 100:>5.1f}%")

    payload = {
        "hf_id": hf_id, "model": spec.name, "block_tokens": block,
        "max_prompt_tokens": max_tokens,
        "kv_bytes_per_token": bpt, "requests_per_config": limit,
        "gpu_cache_gib": gpu_gib, "host_cache_gib": host_gib,
        "trace": trace.name, "configs": rows,
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return payload


def demo() -> None:
    """CPU-safe: exercises the tier bookkeeping without touching CUDA."""
    class FakeTensor:
        def __init__(self, n=1):
            self.n = n

        def clone(self):
            return self

        def to(self, *a, **k):
            return self

        def pin_memory(self):
            return self

    class FakeTorch:
        class cuda:
            @staticmethod
            def empty_cache():
                pass

            @staticmethod
            def synchronize():
                pass

    store = TieredKV(gpu_tokens=1000, host_tokens=2000, bytes_per_token=100,
                     torch=FakeTorch)
    store.put((1, 2), 600, [(FakeTensor(), FakeTensor())])
    store.put((1, 2, 3), 600, [(FakeTensor(), FakeTensor())])   # forces an eviction
    assert store.evictions == 1 and store.offloads == 1
    assert store.best_prefix((1, 2, 3, 4)).key == (1, 2, 3)
    assert store.best_prefix((9,)) is None
    assert store.best_prefix((1,)) is None, "a longer cached key is not a prefix hit"
    layers, ms = store.materialise(store.best_prefix((1, 2, 3)))
    assert len(layers) == 1 and ms >= 0
    print("kvexp demo OK (no GPU touched)")


if __name__ == "__main__":
    demo()
