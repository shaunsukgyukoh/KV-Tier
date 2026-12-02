"""Block-level prefix cache simulator + concurrent KV demand replay.

Two rules make this match how vLLM / SGLang actually behave:

1. Reuse is *prefix contiguous*. A request can only reuse leading blocks; the
   first missing block ends the hit, even if later blocks are cached.
2. Reuse is block granular. A partially filled trailing block is not reusable.

Rule 1 is why eviction depth matters: dropping block 0 of a hot conversation
throws away every deeper block behind it. That is what the `reuse-value` policy
exploits and LRU does not know about.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field

from .traces import Request, Trace

POLICIES = ("infinite", "lru", "fifo", "reuse-value")


@dataclass
class SimResult:
    policy: str
    capacity_blocks: int
    l2_capacity_blocks: int = 0
    requests: int = 0
    query_blocks: int = 0
    l1_hit_blocks: int = 0
    l2_hit_blocks: int = 0
    evictions: int = 0
    l2_evictions: int = 0
    block_size: int = 512
    per_request: list[tuple[int, int, int]] = field(default_factory=list)  # l1,l2,miss blocks

    @property
    def hit_rate(self) -> float:
        return self.l1_hit_blocks / self.query_blocks if self.query_blocks else 0.0

    @property
    def tiered_hit_rate(self) -> float:
        hits = self.l1_hit_blocks + self.l2_hit_blocks
        return hits / self.query_blocks if self.query_blocks else 0.0

    def as_row(self) -> dict:
        return {
            "policy": self.policy,
            "capacity_blocks": self.capacity_blocks,
            "l2_capacity_blocks": self.l2_capacity_blocks,
            "requests": self.requests,
            "query_blocks": self.query_blocks,
            "hit_rate": round(self.hit_rate, 4),
            "tiered_hit_rate": round(self.tiered_hit_rate, 4),
            "l1_hit_blocks": self.l1_hit_blocks,
            "l2_hit_blocks": self.l2_hit_blocks,
            "evictions": self.evictions,
        }


def request_blocks(req: Request, block_size: int) -> list[int]:
    """Block ids a request queries, honouring block granularity.

    Mooncake already gives one hash per 512 tokens. For traces without hashes we
    fall back to "no reuse", which is the honest answer for Azure / BurstGPT.
    """
    if not req.hash_ids:
        return []
    full = req.input_len // block_size
    return list(req.hash_ids[:full]) if full else []


RANKS = 16  # eviction-rank buckets for the reuse-value policy


class PrefixCache:
    """One cache tier. `policy` decides what leaves when it is full.

    Both policies are O(1) per operation: blocks live in per-rank LRU queues and
    eviction pops the LRU block of the worst non-empty rank.

    - lru / fifo     : one rank, so this is plain LRU (what vLLM and SGLang do).
    - reuse-value    : rank = prefix depth - reuse bonus. Deep, rarely reused
                       blocks go first; shallow blocks stay, because evicting a
                       shallow block strands every block behind it.
    """

    def __init__(self, capacity_blocks: int, policy: str = "lru"):
        if policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}")
        self.capacity = capacity_blocks
        self.policy = policy
        self.store: dict[int, dict] = {}  # id -> {freq, depth, rank}
        self.ranks: list[OrderedDict[int, None]] = [OrderedDict() for _ in range(RANKS)]
        self.evictions = 0

    def __contains__(self, bid: int) -> bool:
        return bid in self.store

    def __len__(self) -> int:
        return len(self.store)

    def _rank(self, depth: int, freq: int) -> int:
        if self.policy in ("lru", "fifo", "infinite"):
            return 0
        return max(0, min(RANKS - 1, min(depth, RANKS - 1) - min(freq - 1, 3)))

    def touch(self, bid: int, depth: int) -> None:
        meta = self.store.get(bid)
        if meta is None:
            return
        meta["freq"] += 1
        meta["depth"] = min(meta["depth"], depth)
        new = self._rank(meta["depth"], meta["freq"])
        self.ranks[meta["rank"]].pop(bid, None)
        meta["rank"] = new
        self.ranks[new][bid] = None  # re-append = most recently used

    def insert(self, bid: int, depth: int) -> list[int]:
        """Insert (or refresh) a block. Returns the blocks evicted to make room."""
        if bid in self.store:
            self.touch(bid, depth)
            return []
        if self.capacity <= 0 and self.policy != "infinite":
            return [bid]
        evicted: list[int] = []
        if self.policy != "infinite":
            while len(self.store) >= self.capacity:
                evicted.append(self._evict())
        rank = self._rank(depth, 1)
        self.store[bid] = {"freq": 1, "depth": depth, "rank": rank}
        self.ranks[rank][bid] = None
        return evicted

    def remove(self, bid: int) -> None:
        meta = self.store.pop(bid, None)
        if meta is not None:
            self.ranks[meta["rank"]].pop(bid, None)

    def _evict(self) -> int:
        for rank in range(RANKS - 1, -1, -1):
            q = self.ranks[rank]
            if q:
                bid, _ = q.popitem(last=False)  # head of queue = least recently used
                self.store.pop(bid, None)
                self.evictions += 1
                return bid
        raise RuntimeError("evict from empty cache")


def simulate(trace: Trace, capacity_blocks: int, policy: str = "lru",
             l2_capacity_blocks: int = 0, keep_per_request: bool = False) -> SimResult:
    """Replay a trace through a 1- or 2-tier block cache.

    L1 = GPU KV cache. L2 = host DRAM / CXL pool (optional).
    """
    l1 = PrefixCache(capacity_blocks, policy)
    l2 = PrefixCache(l2_capacity_blocks, "lru" if policy != "infinite" else "infinite") \
        if l2_capacity_blocks else None
    res = SimResult(policy, capacity_blocks, l2_capacity_blocks, block_size=trace.block_size)

    for req in trace.requests:
        blocks = request_blocks(req, trace.block_size)
        res.requests += 1
        res.query_blocks += len(blocks)
        l1_hits = l2_hits = 0
        ended = False  # prefix contiguity: once we miss, nothing deeper counts
        for depth, bid in enumerate(blocks):
            if not ended and bid in l1:
                l1.touch(bid, depth)
                l1_hits += 1
                continue
            if not ended and l2 is not None and bid in l2:
                l2_hits += 1
                l2.remove(bid)  # promote into L1
            else:
                ended = True
            for ev in l1.insert(bid, depth):
                if l2 is not None:
                    l2.insert(ev, depth)
        res.l1_hit_blocks += l1_hits
        res.l2_hit_blocks += l2_hits
        if keep_per_request:
            res.per_request.append((l1_hits, l2_hits, len(blocks) - l1_hits - l2_hits))
    res.evictions = l1.evictions
    res.l2_evictions = l2.evictions if l2 else 0
    return res


def capacity_sweep(trace: Trace, capacities: list[int], policies=("lru", "reuse-value"),
                   l2_capacity_blocks: int = 0) -> list[dict]:
    rows = [simulate(trace, 10**9, "infinite").as_row() | {"capacity_blocks": -1,
                                                           "policy": "infinite"}]
    for pol in policies:
        for cap in capacities:
            rows.append(simulate(trace, cap, pol, l2_capacity_blocks).as_row())
    return rows


def concurrent_kv_demand(trace: Trace, bytes_per_token: float, tpot_ms: float = 20.0,
                         sample_ms: int = 1000) -> list[tuple[float, float]]:
    """(t_seconds, bytes) of KV that must be resident if nothing is ever rejected.

    Each request holds `input_len` immediately and grows one token per tpot until
    its output is done. This is the capacity-planning view of a trace: how much
    KV the workload *demands*, independent of what a given GPU can hold.
    """
    if not trace.requests:
        return []
    t0 = trace.requests[0].ts_ms
    t_end = max(r.ts_ms + r.output_len * tpot_ms for r in trace.requests)
    nbuckets = int((t_end - t0) // sample_ms) + 1
    tokens = [0.0] * nbuckets
    for r in trace.requests:  # each request only touches the buckets it is alive in
        start = max(0, int((r.ts_ms - t0) // sample_ms))
        stop = min(nbuckets - 1, int((r.ts_ms + r.output_len * tpot_ms - t0) // sample_ms))
        for i in range(start, stop + 1):
            t = t0 + i * sample_ms
            if t < r.ts_ms:
                continue
            tokens[i] += r.input_len + min(r.output_len, (t - r.ts_ms) / tpot_ms)
    return [(i * sample_ms / 1000, v * bytes_per_token) for i, v in enumerate(tokens)]


def demo() -> None:
    from .traces import synthetic_agents
    tr = synthetic_agents(n_agents=4, turns=6, shared_prefix_blocks=3, qps=4)

    inf = simulate(tr, 10**9, "infinite")
    assert inf.hit_rate > 0.5, inf.as_row()

    tiny = simulate(tr, 2, "lru")
    assert tiny.hit_rate < inf.hit_rate, (tiny.as_row(), inf.as_row())

    # 2-tier recovers what L1 lost
    tiered = simulate(tr, 2, "lru", l2_capacity_blocks=64)
    assert tiered.tiered_hit_rate > tiny.hit_rate

    # monotonic: more capacity never hurts LRU on this workload
    rates = [simulate(tr, c, "lru").hit_rate for c in (2, 4, 8, 16, 32)]
    assert rates == sorted(rates), rates

    # prefix contiguity actually enforced
    one = simulate(Trace("t", [Request(0, 1536, 10, (1, 2, 3)),
                               Request(1, 1536, 10, (1, 9, 3))], 512), 10**9, "infinite")
    assert one.l1_hit_blocks == 1, one.as_row()  # block 3 cached but unreachable

    dem = concurrent_kv_demand(tr, 147456, tpot_ms=20)
    assert dem and max(b for _, b in dem) > 0
    print("sim demo OK", inf.as_row())


if __name__ == "__main__":
    demo()
