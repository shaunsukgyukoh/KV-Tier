"""Notebooks 05-07: 메모리 계층 배치 / 서빙 지표와 SLO / 양자화·PEFT 메모리."""

from __future__ import annotations

from nbkit import BOOTSTRAP, HEADER, exercise, md, setup, solution, test, write


def nb05():
    cells = [
        md(r"""
# 05. 메모리 계층 — 어떤 KV를 어디에 둘 것인가

""" + HEADER + r"""
### 이 노트북을 왜 만들었나

GPU 메모리는 빠르지만 작습니다. 호스트 DRAM은 크지만 PCIe를 건너야 합니다. CXL 풀은 더 크고 더 멉니다.
SSD는 거의 무한하지만 훨씬 느립니다. **그럼 어떤 KV를 어디에 둘까요?**

이게 지금 메모리 업계가 실제로 푸는 문제입니다. SK hynix는 SC26에서 "곧 쓸 KV는 HBM·DRAM,
나중에 부를 KV는 CXL 풀"이라는 구조를 시연했고, AI Infra Summit에서 **SALT-KV**(재사용 가치와
저장 비용을 함께 평가해 HBM/DRAM/SSD에 배치)를 공개했습니다. 정량 수치는 비공개입니다.

저는 그 빈칸을 공개 데이터로 채우려고 `kvtier/tier.py`와 2계층 시뮬레이터를 만들었습니다.
이 노트북에서 그 핵심 판단식을 직접 구현합니다.

### 계층 비교 (이 프로젝트가 쓰는 값)

| 계층 | 용량 | 대역폭 | 지연 | 고정비용 |
|---|---|---|---|---|
| GPU GDDR6X (3090 Ti) | 24 GiB | 1,008 GB/s | 0.5 µs | 0.05 ms |
| 호스트 DRAM (PCIe 4.0 x16) | 128 GiB | 25 GB/s | 10 µs | 0.3 ms |
| CXL 풀 (가정) | 2 TiB | 64 GB/s | 40 µs | 0.5 ms |
| NVMe SSD | 8 TiB | 6 GB/s | 120 µs | 3 ms |

CXL/HBM4 행은 **가정값**입니다. 그래서 이 프로젝트의 모든 외삽 그림에는 `model-predicted`를 붙입니다.

### 판단 1 — 복원이 재계산보다 싼가 (break-even)

```
복원 시간  = 고정비용 + (토큰수 × 144 KiB) / 링크 대역폭
재계산 시간 = prefill FLOPs / (연산성능 × 효율)       ← 토큰수의 제곱으로 증가
```

이 두 선이 만나는 지점이 break-even입니다. 실제로 계산해 보면 **1~6토큰**입니다.
즉 **블록 하나만 재사용돼도 복원이 이득**입니다. 이게 "느린 메모리라도 있는 게 낫다"의 근거입니다.
"""),
        setup(BOOTSTRAP),
        setup("""
from kvtier import sim, tier, traces
from kvtier.kvcalc import MODELS, GPUS, GiB
m, g = MODELS["qwen3-8b"], GPUS["rtx3090ti"]
for k, t in tier.TIERS.items():
    print(f"{k:16s} {t.capacity_bytes/GiB:8.0f} GiB  {t.bw/1e9:7.0f} GB/s  "
          f"fixed {t.fixed_ms} ms")
"""),
        md(r"""
### 연습 1 — break-even 토큰 수
"""),
        exercise('''
def my_breakeven_tokens(recompute_ms_fn, restore_ms_fn, hi=1 << 20):
    """restore < recompute 가 되는 가장 작은 토큰 수.

    recompute_ms_fn(t), restore_ms_fn(t) 는 토큰 수를 받아 ms를 반환하는 함수.
    힌트: 1부터 하나씩 올려도 되지만, 이진 탐색이 깔끔합니다.
    """
    # TODO
    raise NotImplementedError
'''),
        test('''
rec = lambda t: tier.prefill_ms(m, g, t)
for key in ("dram-pcie4", "cxl-pool", "nvme"):
    res = (lambda k: (lambda t: tier.TIERS[k].restore_ms(m.kv_bytes(t))))(key)
    mine = my_breakeven_tokens(rec, res)
    ref = tier.breakeven_tokens(m, g, key)
    assert mine == ref, (key, mine, ref)
    assert mine < 512, f"{key}: 블록 하나보다 짧아야 한다"
print("연습 1 통과 — 모든 계층에서 블록 1개만 재사용되면 복원이 이득")
'''),
        md(r"""
### 연습 2 — TTFT 예측

캐시 결과를 시간으로 바꿉니다. 요청마다 블록이 세 부류로 나뉩니다.

- **L1 히트** (GPU에 있음) → 비용 거의 0
- **L2 히트** (DRAM/CXL에 있음) → 복원 비용
- **미스** → 재계산 비용

```
TTFT = 오버헤드 + prefill(미스 토큰) + 복원(L2 히트 토큰)
```
"""),
        exercise('''
def my_ttft_ms(l1_blocks, l2_blocks, miss_blocks, block_size, tier_key,
               overhead_ms=5.0):
    """세 종류의 블록 수로 TTFT(ms)를 예측."""
    # TODO:
    #   miss 토큰 = miss_blocks * block_size  → tier.prefill_ms(m, g, miss_tokens)
    #   l2 토큰   = l2_blocks * block_size    → tier.TIERS[tier_key].restore_ms(m.kv_bytes(...))
    #   L1 히트는 0으로 둔다
    raise NotImplementedError
'''),
        test('''
# 전부 미스 vs 전부 L2 히트 — 후자가 훨씬 빨라야 한다
all_miss = my_ttft_ms(0, 0, 16, 512, "dram-pcie4")
all_l2 = my_ttft_ms(0, 16, 0, 512, "dram-pcie4")
all_l1 = my_ttft_ms(16, 0, 0, 512, "dram-pcie4")
assert all_l1 < all_l2 < all_miss, (all_l1, all_l2, all_miss)
assert all_miss / all_l2 > 10, f"복원이 재계산보다 10배 이상 빨라야: {all_miss:.0f} vs {all_l2:.0f}"

# 라이브러리와 일치
ref = tier.ttft_ms(m, g, 16 * 512, {"dram-pcie4": 8 * 512})
mine = my_ttft_ms(0, 8, 16, 512, "dram-pcie4")
assert abs(mine - ref) < 1e-6, (mine, ref)
print(f"연습 2 통과 — 8K 토큰: 전부 미스 {all_miss:.0f} ms / L2 히트 {all_l2:.0f} ms / "
      f"L1 히트 {all_l1:.0f} ms")
'''),
        md(r"""
### 연습 3 (핵심) — 계층 배치 점수

SALT-KV가 말하는 "재사용 가치와 복원 비용을 함께 평가"를 식으로 써 봅시다.
블록 하나에 대해 우리가 아는 것은:

- `freq`: 지금까지 재사용된 횟수 (많으면 또 쓸 확률이 높다)
- `depth`: prefix 깊이 (얕으면 뒤쪽 재사용을 지켜주므로 가치가 높다)
- `age_s`: 마지막 사용 후 경과 시간 (오래됐으면 식었다)
- `size_bytes`: 크기 (같은 자리에 작은 걸 여러 개 두는 게 유리)
- `restore_ms`: 하위 계층에서 복원하는 비용 (복원이 비싸면 위에 둘 가치가 있다)

점수가 높을수록 **빠른 계층(GPU)** 에 둡니다.

```
value = freq × restore_ms          ← 아껴지는 시간
        ÷ (1 + depth)              ← 깊을수록 할인 (고립 위험 적음)
        ÷ (1 + age_s)              ← 식은 건 할인
        ÷ size_GiB                 ← 자리값 대비
```

이건 캐시 이론의 GDSF(Greedy-Dual Size Frequency)를 KV에 맞춘 형태입니다.
"비용 인지(cost-aware)" 라고 부르는 게 이런 것입니다.
"""),
        exercise('''
def my_placement_value(freq, depth, age_s, size_bytes, restore_ms):
    """클수록 빠른 계층에 둘 가치가 높다."""
    # TODO: 위 식을 구현. size는 GiB로 환산해서 나누세요(2**30).
    raise NotImplementedError


def my_place(blocks, gpu_capacity, dram_capacity):
    """blocks: [(block_id, value), ...] → {block_id: 'gpu'|'dram'|'evict'}

    value가 높은 것부터 gpu, 그다음 dram, 넘치면 evict.
    """
    # TODO
    raise NotImplementedError
'''),
        test('''
# 자주 쓰이고 얕고 최근인 블록이 더 높은 점수
hot = my_placement_value(freq=10, depth=0, age_s=1, size_bytes=72 * 2**20, restore_ms=50)
cold = my_placement_value(freq=1, depth=12, age_s=600, size_bytes=72 * 2**20, restore_ms=50)
assert hot > cold * 100, (hot, cold)
# 복원이 비싼 블록은 위에 둘 가치가 크다
assert my_placement_value(2, 1, 1, 2**20, 300) > my_placement_value(2, 1, 1, 2**20, 10)
# 큰 블록은 자리값 때문에 불리
assert my_placement_value(2, 1, 1, 2**20, 50) > my_placement_value(2, 1, 1, 8 * 2**20, 50)

plan = my_place([("a", 9.0), ("b", 1.0), ("c", 5.0), ("d", 0.1)], 1, 2)
assert plan == {"a": "gpu", "c": "dram", "b": "dram", "d": "evict"}, plan
print("연습 3 통과 — 재사용 가치·복원 비용·크기를 함께 본 배치")
'''),
        md(r"""
### 실제 측정 결과 — 그래서 뭐가 중요했나

`results/slo_whatif.json` (Mooncake conversation, Qwen3-8B, 3090 Ti, TTFT SLO 2초):

| 구성 | GPU hit | 계층 합산 hit | TTFT p50 | SLO 충족률 |
|---|---|---|---|---|
| prefix 캐시 없음 | 0% | 0% | 5,119 ms | 28.9% |
| GPU만 (97블록 = 6.8 GiB) | 3.8% | 3.8% | 4,739 ms | 30.9% |
| GPU + 호스트 DRAM (8배) | 3.8% | 4.1% | 4,739 ms | 31.1% |
| GPU + CXL 풀 (64배) | 3.8% | 14.7% | 3,634 ms | **38.2%** |

**핵심은 용량입니다.** 8배 더 큰 DRAM을 붙여도 거의 안 오릅니다(+0.2pp). 64배를 붙이면 뜁니다(+7.3pp).
대역폭을 PCIe에서 CXL로 올린 효과가 아니라, **담을 수 있는 양**이 늘어난 효과입니다.
(합성 멀티에이전트 워크로드에서는 8배만 붙여도 24.7% → 99.7%로 뛰는데, 재사용이 94%라 작은 추가
용량으로도 전부 담기기 때문입니다.)

### 힌트

- `my_breakeven_tokens`: `lo, hi = 1, hi`; `while lo < hi: mid = (lo+hi)//2; ...`
- `my_place`: `sorted(blocks, key=lambda x: -x[1])` 후 인덱스로 구간을 나눕니다.
"""),
        md("### 답안"),
        solution('''
def my_breakeven_tokens(recompute_ms_fn, restore_ms_fn, hi=1 << 20):
    lo = 1
    while lo < hi:
        mid = (lo + hi) // 2
        if restore_ms_fn(mid) < recompute_ms_fn(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def my_ttft_ms(l1_blocks, l2_blocks, miss_blocks, block_size, tier_key,
               overhead_ms=5.0):
    t = overhead_ms + tier.prefill_ms(m, g, miss_blocks * block_size)
    if l2_blocks:
        t += tier.TIERS[tier_key].restore_ms(m.kv_bytes(l2_blocks * block_size))
    return t


def my_placement_value(freq, depth, age_s, size_bytes, restore_ms):
    size_gib = size_bytes / 2**30
    return (freq * restore_ms) / ((1 + depth) * (1 + age_s) * size_gib)


def my_place(blocks, gpu_capacity, dram_capacity):
    ranked = sorted(blocks, key=lambda x: -x[1])
    plan = {}
    for i, (bid, _value) in enumerate(ranked):
        if i < gpu_capacity:
            plan[bid] = "gpu"
        elif i < gpu_capacity + dram_capacity:
            plan[bid] = "dram"
        else:
            plan[bid] = "evict"
    return plan
'''),
        md(r"""
## 면접에서 이걸 어떻게 쓰나

**Q. KV offloading은 언제 이득입니까?**
> 복원 시간이 재계산 시간보다 짧을 때입니다. 복원은 길이에 선형, 재계산은 어텐션 항 때문에 제곱으로
> 늘기 때문에, 제 계산에서는 DRAM·CXL은 1토큰, NVMe도 6토큰에서 이미 복원이 이득입니다. 실질적으로는
> **블록 하나라도 재사용되면 항상 이득**이고, 그래서 진짜 제약은 대역폭이 아니라 **용량과 hit rate**입니다.
> 단, 전송 블록이 너무 작으면 고정비용이 지배합니다. vLLM이 KV 레이아웃을 바꿔 전송 단위를
> 0.5~2 MB로 키운 뒤 TTFT·처리량이 크게 개선된 사례가 그 증거입니다.

**Q. HBM, DRAM, CXL, SSD를 어떻게 나눠 쓰시겠습니까?**
> 재사용 확률과 복원 비용으로 나눕니다. 곧 쓸 KV는 HBM, 세션이 살아있지만 지금 안 쓰는 KV는 DRAM,
> 세션 간에 공유되는 긴 시스템 프롬프트·도구 정의는 용량이 큰 CXL 풀에 둡니다. 제가 구현한 점수식은
> `freq × restore_ms / ((1+depth)(1+age) × size)`이고, 여기서 depth 항은 LLM 특유의 요소입니다 —
> 재사용이 접두사 연속이라 얕은 블록을 잃으면 뒤쪽 전부가 고립됩니다.

**Q. 왜 CXL이 필요합니까? DRAM을 더 꽂으면 안 됩니까?**
> 제 측정에서 무릎점이 trace 1시간 샘플 기준 1~2 TiB였습니다. 노드 로컬로는 어렵고, 더 중요하게는
> **공유 prefix는 노드 간에도 같습니다.** 같은 시스템 프롬프트를 쓰는 요청이 다른 GPU에 가도 같은 KV가
> 필요하니, 풀링해서 한 번만 두는 쪽이 전체 메모리 효율이 좋습니다.
"""),
    ]
    return write("05_memory_tiering.ipynb", "메모리 계층 배치 정책", cells)


def nb06():
    cells = [
        md(r"""
# 06. 서빙 지표 — TTFT, TPOT, goodput을 정확히 말하기

""" + HEADER + r"""
### 이 노트북을 왜 만들었나

성능 얘기는 지표 정의가 틀리면 전부 무의미해집니다. 특히 면접에서 "처리량이 올랐습니다"는
"그래서 사용자 체감은요?"라는 반문을 받습니다. 그 답이 **goodput**입니다.

저는 `kvtier/metrics.py`에 정의를 코드로 고정했습니다. 말로 외우는 대신 함수로 만들면 틀리지 않습니다.

### 네 가지 지표

```
요청 전송 ──────────────────────────────────────► 응답 완료
    │                │        │        │
    │◄─── TTFT ─────►│        │        │          TTFT: 첫 토큰까지. 큐 대기 + prefill 포함
    │                │◄ ITL ►│        │          ITL : 토큰 사이 간격 하나하나
    │                │                │
    │◄──────────── E2EL ──────────────►│          E2EL: 전체 소요 시간

    TPOT = (E2EL - TTFT) / (생성 토큰 수 - 1)      TPOT: 첫 토큰 이후 토큰당 평균
```

왜 TPOT에서 1을 빼나? 첫 토큰은 TTFT에 이미 들어있으니까요. 간격의 개수는 토큰 수보다 하나 적습니다.
(이걸 안 빼면 짧은 응답에서 TPOT이 과소평가됩니다.)

### goodput — 처리량과 다른 것

**처리량(throughput)**: 초당 몇 요청을 끝냈나.
**goodput**: 초당 몇 요청이 **SLO를 지키면서** 끝났나.

```
요청이 좋은 요청 = (TTFT ≤ SLO_ttft) AND (TPOT ≤ SLO_tpot)
goodput = 좋은 요청 수 / 측정 시간
```

둘이 왜 다른가: 배치를 키우면 처리량은 오르지만 TTFT와 TPOT이 나빠집니다. 처리량만 보면
"개선"이지만 사용자는 전부 느려집니다. DistServe(OSDI'24)가 이 정의를 쓴 이유입니다.

### 퍼센타일을 보는 이유

평균 TTFT 500ms가 좋아 보여도 p99가 8초면 100명 중 1명은 떠납니다.
**평균은 보고하지 말고 p50/p90/p99를 보고하세요.**
"""),
        setup(BOOTSTRAP),
        setup("""
from kvtier import metrics
from kvtier.metrics import RequestRecord

# 가짜 측정 결과 5개 (실제로는 replay.py가 서버에서 수집)
records = [
    RequestRecord(ttft=120, e2el=1120, output_tokens=101, input_tokens=2000),
    RequestRecord(ttft=150, e2el=1350, output_tokens=101, input_tokens=2000),
    RequestRecord(ttft=2800, e2el=4000, output_tokens=101, input_tokens=9000),
    RequestRecord(ttft=180, e2el=1600, output_tokens=101, input_tokens=2000),
    RequestRecord(ttft=200, e2el=5200, output_tokens=101, input_tokens=2000),
]
print("라이브러리 요약:", metrics.summarize(records, duration_s=6.0,
                                      ttft_slo_ms=1000, tpot_slo_ms=30))
"""),
        md(r"""
### 연습 1 — 지표 계산
"""),
        exercise('''
def my_percentile(values, p):
    """p 퍼센타일 (0~100), 보간 없이."""
    # TODO
    raise NotImplementedError


def my_tpot(ttft_ms, e2el_ms, output_tokens):
    """첫 토큰 이후 토큰당 평균 시간(ms). 토큰이 1개면 0."""
    # TODO
    raise NotImplementedError


def my_goodput(records, duration_s, ttft_slo_ms, tpot_slo_ms):
    """(goodput_req_per_s, slo_attainment) 반환."""
    # TODO: 두 SLO를 '동시에' 만족한 요청만 센다
    raise NotImplementedError
'''),
        test('''
assert my_percentile([1, 2, 3, 4, 5], 50) == 3
assert my_percentile([1, 2, 3, 4, 5], 99) == 5
assert my_percentile([], 50) == 0
assert abs(my_tpot(120, 1120, 101) - 10.0) < 1e-9
assert my_tpot(100, 100, 1) == 0, "토큰 1개면 간격이 없다"

gp, att = my_goodput(records, 6.0, 1000, 30)
ref = metrics.summarize(records, 6.0, ttft_slo_ms=1000, tpot_slo_ms=30)
assert abs(att - ref["slo_attainment"]) < 1e-9, (att, ref["slo_attainment"])
assert abs(gp - ref["goodput_req_per_s"]) < 1e-9
assert att == 0.6, f"5개 중 3개만 두 SLO를 동시 만족: {att}"

# 라이브러리 퍼센타일과 교차 검증
ttfts = [r.ttft for r in records]
assert my_percentile(ttfts, 99) == ref["ttft_p99"]
print(f"연습 1 통과 — 처리량 {ref['request_throughput']} req/s 인데 "
      f"goodput은 {gp} req/s (충족률 {att*100:.0f}%)")
'''),
        md(r"""
### 연습 2 — Prometheus 카운터로 hit rate 구하기

vLLM은 `/metrics`로 누적 카운터를 노출합니다.

```
vllm:prefix_cache_queries_total{model_name="Qwen/Qwen3-8B"} 1000.0
vllm:prefix_cache_hits_total{model_name="Qwen/Qwen3-8B"} 700.0
```

**중요한 함정 두 개:**
1. **누적값**입니다. 실험 구간의 hit rate를 알려면 전후 스크랩의 **차이**를 써야 합니다.
2. 이름에 `_total`이 붙을 수도 있고, 라벨이 붙어 있습니다. 파서가 둘 다 처리해야 합니다.
3. 구간에 질의가 0건이면 hit rate는 **0이 아니라 정의되지 않음(None)** 입니다.
   0으로 보고하면 "캐시가 하나도 안 맞았다"는 거짓말이 됩니다.
"""),
        exercise('''
def my_parse(text):
    """Prometheus 텍스트 → {metric_name: 합계}. 라벨 무시, _total 접미사 제거."""
    out = {}
    for line in text.splitlines():
        # TODO: 주석(#)과 빈 줄 건너뛰기, 이름과 값 분리, 라벨 처리
        raise NotImplementedError
    return out


def my_hit_rate(before, after, prefix="vllm:prefix_cache"):
    """구간 hit rate. 질의가 0이면 None."""
    # TODO
    raise NotImplementedError
'''),
        test('''
t0 = """# HELP vllm:prefix_cache_queries total queries
vllm:prefix_cache_queries_total{model_name="q"} 1000.0
vllm:prefix_cache_hits_total{model_name="q"} 700.0
vllm:num_preemptions_total{model_name="q"} 3.0
"""
t1 = """vllm:prefix_cache_queries_total{model_name="q"} 3000.0
vllm:prefix_cache_hits_total{model_name="q"} 2500.0
vllm:num_preemptions_total{model_name="q"} 11.0
"""
a, b = my_parse(t0), my_parse(t1)
assert a == metrics.parse_prometheus(t0), (a, metrics.parse_prometheus(t0))
assert a["vllm:prefix_cache_queries"] == 1000.0
assert abs(my_hit_rate(a, b) - 0.9) < 1e-9, "구간 (2500-700)/(3000-1000) = 0.9"
assert abs(my_hit_rate({}, a) - 0.7) < 1e-9, "누적 전체로 보면 0.7"
assert my_hit_rate(b, b) is None, "질의 0건이면 None"
print("연습 2 통과 — 누적 0.7 vs 구간 0.9. 구간을 안 보면 개선을 놓친다")
'''),
        md(r"""
### 연습 3 — 배치를 키우면 goodput은?

처리량과 goodput이 갈라지는 걸 숫자로 봅시다. 단순 모델:

- 배치 크기 B일 때 처리량 = B / (TPOT × 생성길이) 에 비례
- TTFT는 B에 비례해 늘어난다(앞의 요청들을 기다림)
- TPOT도 B에 따라 조금 늘어난다(KV 읽기 증가)
"""),
        exercise('''
def my_sweep_batch(batch_sizes, base_ttft_ms=200, base_tpot_ms=20,
                   gen_len=100, ttft_slo_ms=1000, tpot_slo_ms=30):
    """[(B, throughput, goodput), ...] 반환.

    ttft(B)       = base_ttft_ms * B
    tpot(B)       = base_tpot_ms * (1 + 0.02 * B)
    throughput(B) = B / (tpot(B) * gen_len / 1000)      # req/s
    goodput(B)    = SLO 둘 다 만족하면 throughput, 아니면 0
    """
    # TODO
    raise NotImplementedError
'''),
        test('''
rows = my_sweep_batch([1, 2, 4, 8, 16, 32])
tp = [r[1] for r in rows]
gp = [r[2] for r in rows]
assert tp == sorted(tp), "처리량은 배치와 함께 계속 증가한다"
assert gp[-1] == 0, "큰 배치는 SLO를 깨서 goodput이 0이 된다"
best = max(rows, key=lambda r: r[2])
assert best[0] in (4, 8), f"최적 배치는 중간: {best}"
print(f"연습 3 통과 — 처리량 최대는 B={rows[-1][0]}인데 goodput 최대는 B={best[0]}")
'''),
        md(r"""
### 힌트

- `my_parse`: `name, sep, rest = line.partition("{")` → 라벨이 있으면 `rest.rsplit("}", 1)[-1]`이 값
- `my_hit_rate`: 분모가 0 이하면 `return None`
- `my_sweep_batch`: 조건 `ttft <= ttft_slo and tpot <= tpot_slo`
"""),
        md("### 답안"),
        solution('''
def my_percentile(values, p):
    s = sorted(values)
    if not s:
        return 0
    k = min(len(s) - 1, int(round((p / 100) * (len(s) - 1))))
    return s[k]


def my_tpot(ttft_ms, e2el_ms, output_tokens):
    n = output_tokens - 1
    return (e2el_ms - ttft_ms) / n if n > 0 else 0.0


def my_goodput(records, duration_s, ttft_slo_ms, tpot_slo_ms):
    good = sum(1 for r in records
               if r.ttft <= ttft_slo_ms
               and my_tpot(r.ttft, r.e2el, r.output_tokens) <= tpot_slo_ms)
    return round(good / duration_s, 3), round(good / len(records), 4) if records else 0.0


def my_parse(text):
    out = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name, sep, rest = line.partition("{")
        if sep:
            value = rest.rsplit("}", 1)[-1]
        else:
            name, _, value = line.partition(" ")
        key = name.strip().removesuffix("_total")
        try:
            out[key] = out.get(key, 0.0) + float(value.strip().split()[0])
        except (ValueError, IndexError):
            continue
    return out


def my_hit_rate(before, after, prefix="vllm:prefix_cache"):
    q = after.get(f"{prefix}_queries", 0) - before.get(f"{prefix}_queries", 0)
    h = after.get(f"{prefix}_hits", 0) - before.get(f"{prefix}_hits", 0)
    return h / q if q > 0 else None


def my_sweep_batch(batch_sizes, base_ttft_ms=200, base_tpot_ms=20,
                   gen_len=100, ttft_slo_ms=1000, tpot_slo_ms=30):
    rows = []
    for B in batch_sizes:
        ttft = base_ttft_ms * B
        tpot = base_tpot_ms * (1 + 0.02 * B)
        throughput = B / (tpot * gen_len / 1000)
        ok = ttft <= ttft_slo_ms and tpot <= tpot_slo_ms
        rows.append((B, round(throughput, 3), round(throughput, 3) if ok else 0.0))
    return rows
'''),
        md(r"""
## 면접에서 이걸 어떻게 쓰나

**Q. TTFT와 TPOT을 정의하세요.**
> TTFT는 요청 전송부터 첫 토큰 수신까지로, 큐 대기와 prefill이 모두 포함됩니다. TPOT은 첫 토큰 이후
> 토큰당 평균 시간, 즉 (E2EL − TTFT) / (생성 토큰 수 − 1)입니다. 1을 빼는 건 첫 토큰이 TTFT에 있어서입니다.

**Q. 처리량 대신 goodput을 보는 이유는?**
> 배치를 키우면 처리량은 오르지만 TTFT·TPOT이 함께 나빠져 사용자 경험은 떨어집니다. goodput은
> TTFT와 TPOT SLO를 **동시에** 만족한 요청만 세므로, 둘의 트레이드오프를 하나의 수로 만듭니다.
> DistServe가 쓴 정의이고, vLLM 벤치도 `--goodput ttft:... tpot:...`로 지원합니다.

**Q. 측정에서 조심할 점은?**
> 세 가지입니다. 첫째, 퍼센타일로 보고합니다(평균은 꼬리를 숨깁니다). 둘째, prefix hit rate는 누적
> 카운터의 **구간 증분**으로 계산합니다. 셋째, 설정마다 워밍업 후 3회 반복하고 버전·드라이버·클럭을
> 함께 기록합니다. 소비자 GPU는 클럭·전력 제한이 흔들려서 이게 특히 중요합니다.
"""),
    ]
    return write("06_serving_metrics_slo.ipynb", "서빙 지표와 SLO", cells)


def nb07():
    cells = [
        md(r"""
# 07. 학습·추론 메모리 회계와 양자화 / LoRA

""" + HEADER + r"""
### 이 노트북을 왜 만들었나

이 프로젝트는 추론 메모리(KV 캐시)가 주제지만, 면접에서는 **학습 메모리**도 반드시 물어봅니다.
"24GB 카드로 8B 모델을 파인튜닝할 수 있나요?" 같은 질문은 암산으로 답해야 합니다.
또 양자화는 **용량 문제이면서 동시에 대역폭 문제**라, 노트북 03의 결론과 바로 이어집니다.

### 학습할 때 메모리는 네 덩어리

파라미터 하나당 바이트로 세면 깔끔합니다 (bf16 혼합정밀 + AdamW 기준).

| 항목 | 파라미터당 바이트 | 이유 |
|---|---|---|
| 가중치 (bf16) | 2 | 순전파용 |
| 기울기 (bf16) | 2 | 역전파 결과 |
| AdamW m (fp32) | 4 | 1차 모멘트 |
| AdamW v (fp32) | 4 | 2차 모멘트 |
| master weights (fp32) | 4 | 정밀도 유지용 사본 |
| **합계** | **16** | |

8B 모델이면 **8.19e9 × 16 = 122 GiB**. 24GB 카드로는 전체 파인튜닝이 불가능합니다. 끝.
(여기에 활성값(activations)이 더 붙습니다. 배치 × 시퀀스 길이 × hidden × 레이어에 비례하고,
gradient checkpointing으로 많이 줄일 수 있습니다.)

### LoRA가 푸는 지점

가중치 W는 **얼지고**(gradient 없음), 작은 두 행렬 A(r×k), B(d×r)만 학습합니다.
`W + BA` 형태로 더해집니다. 학습 대상 파라미터가 수백분의 일로 줄면, **기울기와 옵티마이저 상태도
그만큼 줄어듭니다.** 가중치 2바이트/param는 여전히 필요하지만 16 → 거의 2로 떨어집니다.

**QLoRA**는 한 걸음 더 갑니다. 얼린 base 가중치를 **NF4(4비트)** 로 저장합니다.
파라미터당 약 0.5바이트. 8B 모델의 base가 약 4.1 GiB가 되어 24GB에 여유롭게 들어갑니다.

### 추론에서 양자화는 '대역폭 최적화'다

노트북 03을 떠올리세요. decode는 매 스텝 가중치를 **전부 읽습니다**. 가중치가 bf16(16.4 GB)에서
INT4(4.1 GB)로 줄면 읽는 바이트가 4분의 1 → **TPOT도 거의 4분의 1**이 됩니다.
연산이 빨라져서가 아니라 **읽을 게 줄어서** 빨라집니다. 메모리 바운드라서 그렇습니다.
"""),
        setup(BOOTSTRAP),
        setup("""
from kvtier.kvcalc import MODELS, GPUS, GiB, DTYPE_BYTES, fmt_bytes
from kvtier import tier
m, g = MODELS["qwen3-8b"], GPUS["rtx3090ti"]
print(f"{m.name}: {m.params/1e9:.2f}B params, bf16 가중치 {fmt_bytes(m.weight_bytes('bf16'))}")
print("dtype 바이트 표:", DTYPE_BYTES)
"""),
        md(r"""
### 연습 1 — 학습 메모리 회계
"""),
        exercise('''
def my_training_bytes(params, mode="full"):
    """학습에 필요한 바이트(활성값 제외).

    mode:
      "full"  : bf16 가중치 2 + 기울기 2 + AdamW(4+4) + master fp32 4 = 16 B/param
      "lora"  : base 가중치 bf16 2 B/param (얼림) + 학습 대상(=params*0.002)에 16 B/param
      "qlora" : base NF4 0.5 B/param + 학습 대상(=params*0.002)에 16 B/param
    """
    # TODO: 세 경우를 계산해 바이트로 반환
    raise NotImplementedError


def my_fits(params, vram_bytes, mode):
    # TODO: bool
    raise NotImplementedError
'''),
        test('''
full = my_training_bytes(m.params, "full")
lora = my_training_bytes(m.params, "lora")
qlora = my_training_bytes(m.params, "qlora")
assert abs(full - m.params * 16) < 1
assert full / GiB > 100, f"8B 전체 파인튜닝은 100 GiB 이상: {full/GiB:.0f}"
assert lora < full / 6, "LoRA는 최소 6배 이상 절약"
assert qlora < lora
assert not my_fits(m.params, 24 * GiB, "full")
assert my_fits(m.params, 24 * GiB, "qlora")
print(f"연습 1 통과 — full {full/GiB:.0f} GiB / LoRA {lora/GiB:.1f} GiB / "
      f"QLoRA {qlora/GiB:.1f} GiB (24 GiB 카드)")
'''),
        md(r"""
### 연습 2 — LoRA 학습 파라미터 수

LoRA는 레이어마다 `W (d×k)` 대신 `A (r×k)`, `B (d×r)` 두 개를 둡니다.
학습 파라미터 = `r × (d + k)`. rank `r`이 8이나 16이면 원래의 1% 미만입니다.
"""),
        exercise('''
def my_lora_params(d, k, r):
    """한 선형 레이어의 LoRA 학습 파라미터 수."""
    # TODO
    raise NotImplementedError


def my_lora_fraction(d, k, r):
    """원래 레이어 파라미터 수 대비 비율."""
    # TODO
    raise NotImplementedError
'''),
        test('''
assert my_lora_params(4096, 4096, 8) == 8 * (4096 + 4096) == 65536
assert my_lora_params(4096, 11008, 16) == 16 * (4096 + 11008)
frac = my_lora_fraction(4096, 4096, 8)
assert abs(frac - 65536 / (4096 * 4096)) < 1e-12
assert frac < 0.005, f"0.5% 미만이어야: {frac*100:.3f}%"
# rank를 2배로 하면 학습 파라미터도 2배 (선형)
assert my_lora_params(4096, 4096, 16) == 2 * my_lora_params(4096, 4096, 8)
print(f"연습 2 통과 — 4096x4096 레이어, r=8이면 학습 파라미터는 전체의 {frac*100:.3f}%")
'''),
        md(r"""
### 연습 3 — 양자화가 TPOT에 주는 효과

여기서 노트북 03과 합쳐집니다. **읽는 바이트가 줄면 TPOT이 줄어듭니다.**
동시에 가중치가 작아지면 **KV에 쓸 공간이 늘어나** 동시 처리량도 늡니다. 두 효과를 함께 계산합니다.
"""),
        exercise('''
def my_decode_bytes(params, weight_dtype, kv_tokens, kv_bytes_per_token):
    """디코드 한 스텝에 읽는 총 바이트."""
    # TODO: DTYPE_BYTES[weight_dtype] 사용
    raise NotImplementedError


def my_quant_speedup(params, kv_tokens, kv_bytes_per_token,
                     from_dtype="bf16", to_dtype="int4"):
    """양자화 전후 TPOT 비율 (1보다 크면 빨라짐)."""
    # TODO
    raise NotImplementedError


def my_kv_room_gain(vram_bytes, params, from_dtype="bf16", to_dtype="int4",
                    overhead_frac=0.08):
    """양자화로 늘어난 KV 공간(바이트)."""
    # TODO
    raise NotImplementedError
'''),
        test('''
bpt = m.kv_bytes_per_token()
b16 = my_decode_bytes(m.params, "bf16", 0, bpt)
b4 = my_decode_bytes(m.params, "int4", 0, bpt)
assert abs(b16 / b4 - 4) < 1e-6, "가중치만 읽을 때는 정확히 4배"

sp = my_quant_speedup(m.params, 0, bpt)
assert abs(sp - 4) < 1e-6
# KV가 많이 쌓이면 가중치 양자화 효과가 희석된다 (중요한 포인트)
sp8k = my_quant_speedup(m.params, 8192, bpt)
assert 1 < sp8k < 4, f"KV 8K가 있으면 {sp8k:.2f}배로 줄어든다"

gain = my_kv_room_gain(g.vram_bytes, m.params)
assert abs(gain - m.params * (2 - 0.5)) < 1, "가중치에서 아낀 만큼 KV 공간이 된다"
extra_tokens = int(gain // bpt)
assert extra_tokens > 70000
print(f"연습 3 통과 — INT4: TPOT {sp:.1f}배(KV 0) / {sp8k:.2f}배(KV 8K), "
      f"KV 공간 +{gain/GiB:.1f} GiB = +{extra_tokens:,} 토큰")
'''),
        md(r"""
### 왜 `sp8k < 4`가 중요한가

가중치를 4비트로 줄여도 **KV는 그대로**입니다. 컨텍스트가 길어지면 읽는 바이트의 상당 부분이 KV라서
가중치 양자화의 이득이 희석됩니다. 그래서 긴 컨텍스트 서빙에서는 **KV 양자화(FP8 등)와 GQA, KV 압축**이
따로 필요합니다. "가중치만 줄이면 끝"이 아니라는 게 핵심입니다.

이것이 이 프로젝트가 KV 쪽을 파고든 이유이기도 합니다.

### 힌트

- `my_training_bytes`: `trainable = params * 0.002`
- `my_quant_speedup`: 두 `my_decode_bytes`의 비율
- `my_kv_room_gain`: `params * (DTYPE_BYTES[from] - DTYPE_BYTES[to])`
"""),
        md("### 답안"),
        solution('''
def my_training_bytes(params, mode="full"):
    if mode == "full":
        return params * 16
    trainable = params * 0.002
    if mode == "lora":
        return params * 2 + trainable * 16
    if mode == "qlora":
        return params * 0.5 + trainable * 16
    raise ValueError(mode)


def my_fits(params, vram_bytes, mode):
    return my_training_bytes(params, mode) <= vram_bytes


def my_lora_params(d, k, r):
    return r * (d + k)


def my_lora_fraction(d, k, r):
    return my_lora_params(d, k, r) / (d * k)


def my_decode_bytes(params, weight_dtype, kv_tokens, kv_bytes_per_token):
    return params * DTYPE_BYTES[weight_dtype] + kv_tokens * kv_bytes_per_token


def my_quant_speedup(params, kv_tokens, kv_bytes_per_token,
                     from_dtype="bf16", to_dtype="int4"):
    a = my_decode_bytes(params, from_dtype, kv_tokens, kv_bytes_per_token)
    b = my_decode_bytes(params, to_dtype, kv_tokens, kv_bytes_per_token)
    return a / b


def my_kv_room_gain(vram_bytes, params, from_dtype="bf16", to_dtype="int4",
                    overhead_frac=0.08):
    return params * (DTYPE_BYTES[from_dtype] - DTYPE_BYTES[to_dtype])
'''),
        md(r"""
## 면접에서 이걸 어떻게 쓰나

**Q. 학습할 때 메모리는 어떻게 구성됩니까?**
> 가중치, 기울기, 옵티마이저 상태, 활성값입니다. bf16 혼합정밀 + AdamW면 파라미터당 16바이트가
> 기준이고(가중치 2 + 기울기 2 + m·v 8 + master 4), 8B 모델이면 122 GiB로 24GB 카드에선 불가능합니다.
> 활성값은 배치 × 시퀀스 × hidden × 레이어에 비례하고 checkpointing으로 줄입니다.

**Q. LoRA와 QLoRA의 차이는?**
> LoRA는 base를 얼리고 저랭크 A·B만 학습해 기울기·옵티마이저 상태를 거의 없앱니다. 하지만 base
> 가중치는 bf16으로 들고 있어야 합니다. QLoRA는 그 base를 NF4 4비트로 저장해 파라미터당 약 0.5바이트로
> 줄이고 paged optimizer를 씁니다. 8B면 LoRA 약 16 GiB, QLoRA 약 4 GiB 수준이라 24GB에 들어갑니다.

**Q. 양자화는 왜 추론을 빠르게 합니까?**
> 디코드가 메모리 바운드라서입니다. INT4 weight-only면 매 스텝 읽는 바이트가 4분의 1이 되어 TPOT이
> 거의 4분의 1이 됩니다. 단, KV는 그대로라서 컨텍스트가 길면 이득이 희석됩니다 — 제 계산으로
> KV 8K가 쌓이면 4배가 2.2배 수준으로 떨어집니다. 그래서 긴 컨텍스트에서는 KV 쪽(FP8 KV, GQA, 압축)이
> 따로 필요하고, 그게 제가 KV 캐시를 주제로 잡은 이유입니다.

**Q. KV 양자화의 제약은?**
> 품질과 커널 지원입니다. 용량이 반으로 줄어 수용량은 2배가 되지만, FP8 KV는 하드웨어 지원이 갈립니다.
> Ampere(3090 Ti)에서는 지원 보고가 엇갈려서, 저는 용량 효과를 분석식으로만 다루고 실측은 지원이
> 확인되는 장비에서만 덧붙이기로 결정했습니다(`docs/06-DECISIONS.md` D-08).
"""),
    ]
    return write("07_quant_peft_memory.ipynb", "양자화와 PEFT 메모리 회계", cells)
