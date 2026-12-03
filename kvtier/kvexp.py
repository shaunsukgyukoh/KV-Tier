"""Mechanism-level KV tiering experiment on real tensors (needs CUDA).

    python -m kvtier.cli kvexp --hf Qwen/Qwen3-8B --model qwen3-8b

What the simulator asserts, this measures for real:

  * prefix reuse actually skips prefill  -> measured TTFT with and without a hit
  * a capacity-limited GPU cache evicts  -> measured hit rate at a given GiB
  * a host tier restores over PCIe       -> measured restore ms for real KV bytes
  * an NVMe tier restores from disk      -> measured restore ms, page cache bypassed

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
    path: Path | None = None          # set when the second tier is a file on NVMe
    shapes: list = field(default_factory=list)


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
    restore_bytes: list[int] = field(default_factory=list)
    evictions: int = 0
    offloads: int = 0
    restore_ms_l2: list[float] = field(default_factory=list)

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
            # second-tier restores only: bytes moved / time, the tier's effective bandwidth
            "l2_restore_gbps": (round(sum(self.restore_bytes) / sum(
                ms for ms, b in zip(self.restore_ms_l2, self.restore_bytes)) / 1e6, 2)
                if self.restore_bytes else None),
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
    """GPU tier + optional second tier, both capped in tokens, LRU eviction.

    The second tier is pinned host memory, or files on NVMe when `disk_dir` is set.
    """

    def __init__(self, gpu_tokens: int, host_tokens: int, bytes_per_token: float, torch,
                 disk_dir: Path | None = None):
        self.gpu_tokens = gpu_tokens
        self.host_tokens = host_tokens
        self.disk_dir = disk_dir
        self._buf = None                  # reusable pinned read buffer for the disk tier
        if disk_dir is not None:
            disk_dir.mkdir(parents=True, exist_ok=True)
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
        for e in self.entries:
            if e.key == key and e.path is not None:
                e.path.unlink(missing_ok=True)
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
                old = min(host, key=lambda e: e.last_used)
                self.entries.remove(old)
                if old.path is not None:
                    old.path.unlink(missing_ok=True)
            if self.disk_dir is not None:
                self._spill(victim)
            else:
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

    # -- disk tier --------------------------------------------------------
    def _spill(self, victim: Entry) -> None:
        """Write the entry's KV to one file, then drop it from the page cache so a
        later restore really reads the SSD (this box has 61 GB of RAM to hide it in)."""
        torch = self.torch
        victim.shapes = [(tuple(k.shape), tuple(v.shape), k.dtype, k.element_size())
                         for k, v in victim.layers]
        victim.path = self.disk_dir / f"kv_{id(victim):x}_{self.clock}.bin"
        with open(victim.path, "wb") as f:
            for k, v in victim.layers:
                for t in (k, v):
                    f.write(t.contiguous().view(-1).view(torch.uint8).cpu().numpy().data)
            f.flush()
            os.fsync(f.fileno())
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        victim.layers = []

    def _read_disk(self, entry: Entry) -> list:
        torch = self.torch
        n = entry.path.stat().st_size
        if self._buf is None or self._buf.numel() < n:
            self._buf = torch.empty(n, dtype=torch.uint8, pin_memory=True)
        view = memoryview(self._buf.numpy())[:n]
        with open(entry.path, "rb", buffering=0) as f:
            got = 0
            while got < n:
                got += f.readinto(view[got:])
        dev = self._buf[:n].to("cuda", non_blocking=True)
        layers, off = [], 0
        for ks, vs, dt, esize in entry.shapes:
            pair = []
            for shape in (ks, vs):
                size = esize * _numel(shape)
                pair.append(dev[off:off + size].view(dt).view(shape))
                off += size
            layers.append(tuple(pair))
        return layers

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
        elif entry.path is not None:
            layers = self._read_disk(entry)
        else:
            layers = [(k.to("cuda", non_blocking=True), v.to("cuda", non_blocking=True))
                      for k, v in entry.layers]
        torch.cuda.synchronize()
        return layers, (time.perf_counter() - t0) * 1e3


def _numel(shape) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def _make_cache(layers: list):
    """A DynamicCache from per-layer (k, v), across transformers versions."""
    from transformers import DynamicCache
    if hasattr(DynamicCache, "from_legacy_cache"):           # <= 4.5x
        return DynamicCache.from_legacy_cache(tuple(layers))
    return DynamicCache(ddp_cache_data=layers)


def _clone_prefix(cache, upto: int, torch) -> list:
    """Per-layer (k, v) copies of the first `upto` positions of a live cache."""
    if isinstance(cache, (tuple, list)):  # transformers 4.x legacy ((k, v), ...) return
        return [(k[:, :, :upto, :].clone(), v[:, :, :upto, :].clone()) for k, v in cache]
    if hasattr(cache, "key_cache") and not hasattr(cache, "layers"):  # transformers 4.x
        return [(k[:, :, :upto, :].clone(), v[:, :, :upto, :].clone())
                for k, v in zip(cache.key_cache, cache.value_cache)]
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
               limit: int, max_tokens: int = 4096,
               disk_dir: Path | None = None) -> ExpResult:
    res = ExpResult(config)
    store = TieredKV(gpu_tokens, host_tokens, spec.kv_bytes_per_token(), torch, disk_dir)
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
                    cache = _make_cache([
                        (k[:, :, :prefix_tokens, :], v[:, :, :prefix_tokens, :])
                        for k, v in layers])
                    res.gpu_hits += hit.on_gpu
                    res.host_hits += (not hit.on_gpu)
                    res.restore_ms.append(restore_ms)
                    if not hit.on_gpu:
                        res.restore_ms_l2.append(restore_ms)
                        res.restore_bytes.append(hit.nbytes)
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
    for e in store.entries:
        if e.path is not None:
            e.path.unlink(missing_ok=True)
    store.entries.clear()
    gc.collect()
    torch.cuda.empty_cache()
    return res


def run(hf_id: str, spec: ModelSpec, trace: Trace, block: int = 256, limit: int = 60,
        gpu_gib: float = 3.0, host_gib: float = 12.0, dtype: str = "bfloat16",
        out_path: Path | None = None, max_tokens: int = 4096, l2: str = "host",
        disk_dir: Path | None = None, sweep_gib: tuple = (),
        nvme_gib: float | None = None) -> dict:
    """`l2` picks the second tier (host, nvme or both); `sweep_gib` adds a GPU-only
    row per capacity so the hit-rate curve can be read across its knee."""
    import torch
    os.environ.setdefault("DISABLE_KERNEL_MAPPING", "1")
    from .hwbench import load_hf_model

    model, attn = load_hf_model(hf_id, dtype)
    bpt = spec.kv_bytes_per_token("bf16" if dtype == "bfloat16" else dtype)
    gpu_tokens = int(gpu_gib * GiB // bpt)
    host_tokens = int(host_gib * GiB // bpt)

    configs = [("no prefix cache", 0, 0, None)]
    for gib in sorted(set(sweep_gib) | {gpu_gib}):
        configs.append((f"GPU only ({gib:g} GiB)", int(gib * GiB // bpt), 0, None))
    if l2 in ("host", "both"):
        configs.append((f"GPU + pinned host ({host_gib:g} GiB)", gpu_tokens, host_tokens, None))
    if l2 in ("nvme", "both"):
        nvme_gib = host_gib if nvme_gib is None else nvme_gib
        configs.append((f"GPU + NVMe ({nvme_gib:g} GiB)", gpu_tokens, int(nvme_gib * GiB // bpt),
                        disk_dir or Path("data") / "kvspill"))
    rows = []
    for name, g, h, ddir in configs:
        r = run_config(model, 30000, spec, trace, torch, name, g, h, block, limit,
                       max_tokens, ddir)
        rows.append({**r.as_row(), "gpu_tokens": g, "host_tokens": h,
                     "l2_tier": "nvme" if ddir else ("pinned-host" if h else None)})
        print(f"  {name:<30} {rows[-1]['ttft_p50_ms']:>8} ms p50  "
              f"reuse {rows[-1]['token_reuse_rate'] * 100:>5.1f}%  "
              f"gpu hit {rows[-1]['gpu_hit_rate'] * 100:>5.1f}%  "
              f"host hit {rows[-1]['host_hit_rate'] * 100:>5.1f}%")

    payload = {
        "hf_id": hf_id, "model": spec.name, "block_tokens": block,
        "max_prompt_tokens": max_tokens,
        "kv_bytes_per_token": bpt, "requests_per_config": limit,
        "gpu_cache_gib": gpu_gib, "host_cache_gib": host_gib, "l2": l2,
        "sweep_gib": list(sweep_gib), "nvme_cache_gib": nvme_gib, "attn_implementation": attn,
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
