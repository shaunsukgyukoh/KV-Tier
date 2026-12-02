"""Trace replayer against any OpenAI-compatible server (vLLM, SGLang).

Why not `vllm bench serve`: we must preserve the *prefix sharing structure* of
the trace (hash_ids -> identical leading token ids), and we need per-request
hit/miss accounting. Arrival times come from the trace, so queueing is real.

GPU-optional: nothing else in this repo imports it, so the offline analysis runs
on a laptop without CUDA.
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from .metrics import RequestRecord, summarize
from .traces import Trace, to_prompt_tokens


def send_one(base_url: str, model: str, prompt_token_ids: list[int], max_tokens: int,
             timeout: float = 600.0, ignore_eos: bool = True) -> RequestRecord:
    import requests  # imported lazily: offline analysis must not need it

    payload = {
        "model": model,
        "prompt": prompt_token_ids,
        "max_tokens": max_tokens,
        "min_tokens": max_tokens if ignore_eos else None,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": ignore_eos,
    }
    payload = {k: v for k, v in payload.items() if v is not None}
    t0 = time.perf_counter()
    ttft = None
    itls: list[float] = []
    last = t0
    ntok = 0
    try:
        with requests.post(base_url.rstrip("/") + "/v1/completions", json=payload,
                           stream=True, timeout=timeout) as r:
            r.raise_for_status()
            for raw in r.iter_lines(decode_unicode=True):
                if not raw or not raw.startswith("data:"):
                    continue
                body = raw[5:].strip()
                if body == "[DONE]":
                    break
                chunk = json.loads(body)
                text = (chunk.get("choices") or [{}])[0].get("text", "")
                if not text:
                    continue
                now = time.perf_counter()
                if ttft is None:
                    ttft = (now - t0) * 1e3
                else:
                    itls.append((now - last) * 1e3)
                last = now
                ntok += 1
    except Exception as exc:  # a failed request is data, not a crash
        return RequestRecord(ttft=0, e2el=(time.perf_counter() - t0) * 1e3,
                             output_tokens=0, input_tokens=len(prompt_token_ids),
                             error=f"{type(exc).__name__}: {exc}"[:200])
    return RequestRecord(ttft=ttft or 0.0, e2el=(time.perf_counter() - t0) * 1e3,
                         output_tokens=ntok, input_tokens=len(prompt_token_ids),
                         itls=itls)


def replay(trace: Trace, base_url: str, model: str, speedup: float = 1.0,
           limit: int | None = None, max_concurrency: int = 64,
           max_output: int = 128, vocab: int = 30000) -> tuple[list[RequestRecord], float]:
    """Fire requests at trace timestamps (compressed by `speedup`)."""
    reqs = trace.requests[:limit] if limit else trace.requests
    t_zero = reqs[0].ts_ms if reqs else 0
    records: list[RequestRecord] = []
    lock = threading.Lock()
    start = time.perf_counter()

    def job(req):
        due = (req.ts_ms - t_zero) / 1e3 / speedup
        delay = due - (time.perf_counter() - start)
        if delay > 0:
            time.sleep(delay)
        toks = to_prompt_tokens(req, trace.block_size, vocab)
        rec = send_one(base_url, model, toks, min(max_output, max(1, req.output_len)))
        with lock:
            records.append(rec)

    with ThreadPoolExecutor(max_workers=max_concurrency) as pool:
        list(pool.map(job, reqs))
    return records, time.perf_counter() - start


def demo() -> None:
    from .traces import synthetic_agents
    tr = synthetic_agents(n_agents=2, turns=2)
    toks = to_prompt_tokens(tr.requests[0], tr.block_size)
    assert len(toks) == tr.requests[0].input_len
    # offline sanity on the summariser path used after a real run
    recs = [RequestRecord(50, 550, 51, 100), RequestRecord(80, 900, 51, 100)]
    s = summarize(recs, 1.0, ttft_slo_ms=100, tpot_slo_ms=20)
    assert s["slo_attainment"] == 1.0, s
    print("replay demo OK (no server contacted)")


if __name__ == "__main__":
    demo()
