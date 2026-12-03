"""Basics b13-b16: 메모리 계층과 오프로딩 / 양자화·학습 메모리 / 분산 / 실험 방법론과 프로젝트 말하기."""

from __future__ import annotations

from nb_basics_a import day_plan
from nbkit import BOOTSTRAP, HEADER, exercise, md, setup, solution, test, write


# ---------------------------------------------------------------------------
def b13():
    cells = [
        md(r"""
# b13. 메모리 계층과 KV 오프로딩 — 이 프로젝트의 핵심 주장
""" + HEADER + day_plan(12, "약 2.5시간", [
            "1절 + 연습 1: 재계산 vs 복원, 손익분기 (Orin + NVMe 실측값으로)",
            "2절 + 연습 2: 접두사 연속 규칙 — 블록이 '있어도' 못 쓰는 경우",
            "연습 3: 2계층 LRU 캐시 시뮬레이터 (오늘의 핵심, 손으로 먼저 추적해 보기)",
            "3절: reuse-value 정책, 무릎점, '용량이지 대역폭이 아니다'",
            "심화: notebooks/02_prefix_cache_sim.ipynb, 05_memory_tiering.ipynb",
            "면접: 포트폴리오 3·5·7면을 그림 없이 설명하기",
        ]) + r"""
### 왜 이걸 하나

이 프로젝트의 결론은 **"KV 캐시는 연산 문제가 아니라 메모리 용량 문제다"** 입니다. 오늘 그 결론을 세 개의 계산으로 직접 만듭니다.
(1) 복원은 재계산보다 압도적으로 싸다 → (2) 그러니 문제는 "얼마나 빨리 옮기나"가 아니라 "어디에 담아 두나" →
(3) 담을 곳(용량)을 늘리면 히트가 늘고 TTFT가 준다.

---

## 1. 재계산 vs 복원

캐시 히트가 GPU 밖(2차 계층)에서 나면 KV를 GPU로 **복원**해야 합니다. 안 하면 그 부분을 **재계산(prefill)** 해야 합니다.

```
재계산(n) ≈ [2·N·n  +  2·L·n²·(Hq·d)] / (FLOPS × 효율)     ← 어텐션 항 때문에 n²로 증가
복원(n)   ≈ 고정비용 + n × (KV 바이트/토큰) / 계층 대역폭  ← 선형
```

재계산은 토큰당 수 GFLOP(7B면 약 15 GFLOP), 복원은 토큰당 56~144 KiB. 웬만한 계층이면 **복원이 이깁니다.**
손익분기(복원이 재계산보다 싸지는 최소 길이)가 짧을수록 "한 블록만 재사용돼도 복원이 이득"입니다.

### 연습 1
- `my_recompute_ms(n, params, layers, q_dim, peak_flops, eff)`
- `my_restore_ms(n, bpt, bw, fixed_ms)`
- `my_breakeven(…)`: 복원 < 재계산이 되는 최소 n (1부터 순서대로 찾아도 됩니다)

Orin 실측값: GEMM 21.4 TFLOPS, prefill 효율 약 0.7, **NVMe 복원 실효 1.59 GB/s**(kvexp 실측), 고정비용은 넉넉히 3 ms로.
"""),
        setup(BOOTSTRAP),
        setup(r"""
import numpy as np
from collections import OrderedDict
Q25 = dict(params=7_615_616_512, layers=28, q_dim=28 * 128, bpt=57_344)
ORIN = dict(peak_flops=21.4e12, eff=0.7)
NVME = dict(bw=1.59e9, fixed_ms=3.0)
print("Qwen2.5-7B / Orin / NVMe 실측값 로드")
"""),
        exercise(r'''
def my_recompute_ms(n, params, layers, q_dim, peak_flops, eff):
    # TODO
    raise NotImplementedError


def my_restore_ms(n, bpt, bw, fixed_ms):
    # TODO
    raise NotImplementedError


def my_breakeven(params, layers, q_dim, bpt, peak_flops, eff, bw, fixed_ms, max_n=1_000_000):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
rec = my_recompute_ms(4096, Q25["params"], Q25["layers"], Q25["q_dim"], **ORIN)
res = my_restore_ms(4096, Q25["bpt"], **NVME)
assert 4000 < rec < 6000, rec
assert 140 < res < 160, res
be = my_breakeven(Q25["params"], Q25["layers"], Q25["q_dim"], Q25["bpt"], **ORIN, **NVME)
assert 1 <= be <= 5, be
assert my_recompute_ms(8192, Q25["params"], Q25["layers"], Q25["q_dim"], **ORIN) > 2 * rec, "n^2 항 때문에 2배보다 더"
print(f"연습 1 통과 — 4K 프롬프트: 재계산 {rec:.0f} ms vs NVMe 복원 {res:.0f} ms ({rec / res:.0f}배); 손익분기 {be}토큰")
'''),
        md(r"""
**가장 느린 계층인 SSD조차 몇 토큰이면 손익분기를 넘습니다.** 블록 하나(256~512토큰)만 재사용돼도 복원이 이득입니다.
그래서 설계의 질문은 "대역폭이 충분한가"가 아니라 **"담을 자리가 있는가"** 가 됩니다. Orin 실측에서 NVMe 복원은 평균 11 ms로
TTFT(약 2.3초)의 0.5% 미만이었습니다.

## 2. 접두사 연속 규칙

블록 [A, B, C, D]가 필요한데 캐시에 A, C, D가 있고 B가 없으면 → **A만** 쓸 수 있습니다. B를 새로 계산하는 순간,
C와 D의 KV는 "B를 본 뒤의" 값이어야 하는데 캐시의 C, D가 그 B와 같은 B를 봤다는 보장은 해시 체인(b09)이 이미 해 줬지만,
엔진은 B의 KV가 없으면 B부터 끝까지 다시 계산해야 합니다(어텐션이 앞을 다 보니까). 실제 엔진은 **첫 미스에서 재사용을 멈춥니다.**

### 연습 2 — `my_prefix_hits(needed, cached)`: 앞에서부터 연속으로 캐시에 있는 블록 수
"""),
        exercise(r'''
def my_prefix_hits(needed, cached):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
assert my_prefix_hits(list("ABCD"), set("ACD")) == 1
assert my_prefix_hits(list("ABCD"), set("ABCD")) == 4
assert my_prefix_hits(list("ABCD"), set("BCD")) == 0, "첫 블록이 없으면 아무것도 못 쓴다"
print("연습 2 통과 — 그래서 얕은(앞쪽) 블록일수록 가치가 크다")
'''),
        md(r"""
### 연습 3 — 2계층 LRU 캐시 `my_two_tier(requests, l1_cap, l2_cap)`

이 프로젝트 시뮬레이터(`kvtier/sim.py`)와 실측 코드(`kvtier/kvexp.py`의 `TieredKV`)의 핵심을 축소한 것입니다.

규칙(각 요청은 블록 ID 리스트):
1. 앞에서부터 블록을 봅니다. **L1에 있으면** L1 히트(최근 사용으로 이동).
   **L2에 있으면** L2 히트: L2에서 빼서 L1에 넣음(승격).
   **둘 다 없으면** 미스 — 그 블록과 **이후 모든 블록은 미스**(접두사 연속). 미스 블록은 계산 후 L1에 넣음.
2. L1에 넣다가 넘치면 L1의 가장 오래된 블록을 **L2로 내림**(강등). L2가 넘치면 L2의 가장 오래된 것은 버림.
   `l2_cap=0`이면 L2 없음(강등된 블록은 바로 버려짐).
3. 반환: `(l1_hits, l2_hits, misses)` 전체 합계

손으로 먼저 추적해 보세요: l1=2, l2=2, 요청 `[A,B]`, `[A,B,C]`, `[A,B]` → 답은 (2, 2, 3). L2가 없으면 (2, 0, 5).
"""),
        exercise(r'''
def my_two_tier(requests, l1_cap, l2_cap):
    l1, l2 = OrderedDict(), OrderedDict()
    l1_hits = l2_hits = misses = 0
    # TODO: 보조 함수 insert_l1(b)를 만들면 편합니다 (넘치면 강등, L2도 넘치면 버림)
    raise NotImplementedError
'''),
        test(r'''
reqs = [list("AB"), list("ABC"), list("AB")]
assert my_two_tier(reqs, 2, 2) == (2, 2, 3)
assert my_two_tier(reqs, 2, 0) == (2, 0, 5)
# 에이전트 워크로드 축소판: 에이전트 8명이 각자 긴 공통 접두사를 번갈아 재사용
agents = [[f"sys", f"tools", f"a{i}_0", f"a{i}_1", f"a{i}_2"] for i in range(8)]
work = [agents[i % 8] for i in range(64)]
small = my_two_tier(work, 6, 0)
tiered = my_two_tier(work, 6, 48)
assert small[0] + small[1] < tiered[0] + tiered[1]
print(f"연습 3 통과 — GPU만(6블록): 히트 {small[0]}, 미스 {small[2]} / "
      f"+2차 계층(48블록): 히트 {tiered[0] + tiered[1]}, 미스 {tiered[2]}")
'''),
        md(r"""
위 결과가 포트폴리오 5면의 "GPU 1.5 GiB 캐시는 히트 0%, 2차 계층을 붙이자 TTFT 6.3배"와 같은 현상입니다. 에이전트가 많으면
한 에이전트의 다음 턴이 올 때쯤 그 KV는 이미 GPU에서 밀려나 있습니다. **용량이 재방문 간격보다 작으면 캐시는 아예 작동하지 않습니다.**

## 3. 이 프로젝트가 측정한 것 (외워 두세요)

| 질문 | 답 | 근거 |
|---|---|---|
| 재사용은 얼마나 있나 | Mooncake 대화형 33.8%, 도구·에이전트 52.1% (무한 캐시 상한) | 시뮬레이터, 4,000요청 |
| 다 담으려면 얼마나 필요한가 | 무릎점(상한의 90%) 대화형 2,304 GiB, 에이전트 1,152 GiB | 시뮬레이터 |
| 24 GB GPU 한 장으로는 | GPU 히트 3.76% | 시뮬레이터 + 3090 Ti 실측 상수 |
| 2차 계층을 8배 vs 64배로 | SLO +0.2pp vs +7.0pp → **용량이 효과를 만든다** | 시뮬레이터 + 실측 보정 |
| 메커니즘이 실물에서도 맞나 | 복원 시간 예측 오차 2.5%, 에이전트 TTFT p50 6.3배 | kvexp 실측 (3090 Ti) |
| 엔진에서도 맞나 | vLLM prefix caching ON: TTFT p50 −29.5%, 용량 절반 → 히트 30.0→25.8% | vLLM 실측 (WSL2) |
| GPU 한 장 너머에서는 | Orin GPU 2·8·16 GiB 재사용 10.2→12.2%, +NVMe 32 GiB 19.4%, TTFT 1.43배 | kvexp 실측 (Orin) |
| 시뮬레이터를 믿어도 되나 | Orin GPU 2·8·16 GiB의 실측 재사용률 = CPU 재연 예측과 정확히 일치 | 실측 vs 재연 |

**reuse-value 정책**: LRU는 "오래 안 쓴 것"을 버리지만, 접두사 연속 규칙 때문에 **얕은 블록이 더 가치 있습니다**(블록 0을 버리면 뒤가
전부 고립). 그래서 축출 순위를 `깊이 − 재사용 횟수`로 매기고 같은 순위 안에서만 LRU를 씁니다. 용량이 빡빡할 때 LRU 대비 최대
+7.3pp(toolagent), 용량이 넉넉하면 차이가 사라집니다 — **정책은 용량이 부족할 때만 의미가 있습니다.**

## 현업 메모

- 실제 시스템: **LMCache**(vLLM에 붙는 KV 계층 캐시: CPU, 디스크, 원격), **Mooncake Store**(분산 KV 풀, RDMA),
  vLLM의 KV offloading 커넥터, NVIDIA Dynamo의 KV 블록 매니저. 업계 방향이 "KV를 1급 데이터로 관리"입니다.
- **CXL**: PCIe 물리층 위에서 메모리 의미론(load/store)으로 CPU에 메모리를 붙이는 표준. 용량은 DRAM급으로 크고 대역폭은 PCIe급.
  이 프로젝트의 결론("용량이 대역폭보다 중요")은 CXL 메모리 풀이 KV 계층으로 쓸모 있다는 주장과 같은 방향입니다.
- NVMe 측정의 함정: 방금 쓴 파일은 페이지 캐시(RAM)에서 읽혀 SSD 속도가 아닙니다. `fsync` 후 `posix_fadvise(DONTNEED)`로
  캐시에서 내리거나 `O_DIRECT`를 씁니다. 이 프로젝트가 1.59 GB/s를 "실제 SSD 읽기"라고 말할 수 있는 근거입니다.
- 통합 메모리(Orin)에서는 "호스트 계층"이 같은 메모리 풀이라 의미가 없고, zero-copy로 복원 자체를 없앨 수도 있습니다
  (`unified-zerocopy` 행은 측정이 아니라 상한으로 표기했습니다).

## 면접에서 이걸 어떻게 쓰나

**Q. KV를 CPU나 SSD로 내리면 느려지지 않나요?**
> 복원은 선형, 재계산은 길이의 제곱으로 늘어서 복원이 거의 항상 쌉니다. 실측으로 Orin의 NVMe에서 복원은 평균 11 ms, TTFT의 0.5% 미만이었고
> 손익분기는 수 토큰입니다. 그래서 질문은 전송 속도가 아니라 재사용될 KV를 담아 둘 용량이 있느냐입니다.

**Q. LRU가 KV 캐시에 최적이 아닌 이유는?**
> 재사용이 접두사 연속이라 앞쪽 블록이 사라지면 뒤쪽 블록은 캐시에 있어도 쓸 수 없습니다. LRU는 이 의존 구조를 모릅니다. 그래서 깊이와
> 재사용 빈도로 순위를 매긴 정책을 만들었고, 용량이 부족할 때 LRU보다 히트율이 높았습니다.
"""),
        md("### 답안"),
        solution(r'''
def my_recompute_ms(n, params, layers, q_dim, peak_flops, eff):
    flops = 2 * params * n + 2 * layers * n * n * q_dim
    return flops / (peak_flops * eff) * 1e3


def my_restore_ms(n, bpt, bw, fixed_ms):
    return fixed_ms + n * bpt / bw * 1e3


def my_breakeven(params, layers, q_dim, bpt, peak_flops, eff, bw, fixed_ms, max_n=1_000_000):
    for n in range(1, max_n + 1):
        if my_restore_ms(n, bpt, bw, fixed_ms) < my_recompute_ms(n, params, layers, q_dim, peak_flops, eff):
            return n
    return None


def my_prefix_hits(needed, cached):
    k = 0
    for b in needed:
        if b not in cached:
            break
        k += 1
    return k


def my_two_tier(requests, l1_cap, l2_cap):
    l1, l2 = OrderedDict(), OrderedDict()
    l1_hits = l2_hits = misses = 0

    def insert_l1(b):
        l1[b] = True
        l1.move_to_end(b)
        if len(l1) > l1_cap:
            old, _ = l1.popitem(last=False)
            if l2_cap > 0:
                l2[old] = True
                l2.move_to_end(old)
                if len(l2) > l2_cap:
                    l2.popitem(last=False)

    for req in requests:
        missed = False
        for b in req:
            if not missed and b in l1:
                l1_hits += 1
                l1.move_to_end(b)
            elif not missed and b in l2:
                l2_hits += 1
                del l2[b]
                insert_l1(b)
            else:
                missed = True
                misses += 1
                l2.pop(b, None)
                insert_l1(b)
    return l1_hits, l2_hits, misses
'''),
    ]
    return write("b13_memory_tiering_offload.ipynb", "메모리 계층과 KV 오프로딩", cells)


# ---------------------------------------------------------------------------
def b14():
    cells = [
        md(r"""
# b14. 양자화, 압축, 그리고 학습 메모리
""" + HEADER + day_plan(13, "약 2.5시간 (b15와 같은 날)", [
            "1~2절 + 연습 1: 대칭 양자화를 직접 구현, 오차 한계 확인",
            "연습 2: 이상치 하나가 텐서 전체를 망치는 이유와 그룹 양자화",
            "3절: 가중치 양자화(GPTQ, AWQ), W8A8, KV 양자화 — 무엇이 TPOT을 줄이나",
            "4절 + 연습 3: 학습 메모리 16바이트/파라미터, LoRA",
            "심화: notebooks/07_quant_peft_memory.ipynb",
            "면접 질문",
        ]) + r"""
### 왜 이걸 하나

메모리가 병목이라면 가장 직접적인 해결책은 **숫자를 작게 만드는 것**입니다. 디코드가 대역폭 바운드라서(b10), 가중치를 4비트로
줄이면 읽는 바이트가 1/4 → TPOT 하한도 1/4입니다. 면접에서 "양자화하면 왜 빨라지나요?"에 "계산이 줄어서"라고 답하면 틀립니다.
**"읽어야 할 바이트가 줄어서"** 가 정답입니다(INT4 행렬곱은 보통 다시 FP16으로 풀어서 계산합니다).

---

## 1. 대칭 양자화

실수 텐서 x를 b비트 정수로:

```
scale = max|x| / (2^(b-1) - 1)          # INT8이면 127
q     = round(x / scale)  ∈ [-(2^(b-1)-1), 2^(b-1)-1]
x̂     = q × scale                       # 역양자화
오차  |x - x̂| ≤ scale / 2
```

**비대칭 양자화**는 zero-point를 더해 [min, max] 범위를 쓰고, 활성값(ReLU 후 양수만 있는 등)에 유리합니다.

### 연습 1 — `my_quantize(x, bits)` → (q, scale), `my_dequantize(q, scale)`
"""),
        setup(BOOTSTRAP),
        setup(r"""
import numpy as np
rng = np.random.default_rng(0)
print("준비 완료")
"""),
        exercise(r'''
def my_quantize(x, bits):
    # TODO
    raise NotImplementedError


def my_dequantize(q, scale):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
x = rng.standard_normal(4096)
for bits in (8, 4):
    q, s = my_quantize(x, bits)
    lim = 2 ** (bits - 1) - 1
    assert q.min() >= -lim and q.max() <= lim
    assert np.abs(my_dequantize(q, s) - x).max() <= s / 2 + 1e-12
e8 = np.abs(my_dequantize(*my_quantize(x, 8)) - x).mean()
e4 = np.abs(my_dequantize(*my_quantize(x, 4)) - x).mean()
assert e4 > 10 * e8
print(f"연습 1 통과 — 평균 오차 INT8 {e8:.4f}, INT4 {e4:.4f}")
'''),
        md(r"""
## 2. 이상치(outlier)와 그룹 양자화

scale이 **최댓값**으로 정해지니, 값 하나가 크게 튀면 나머지 전부가 거칠게 양자화됩니다. LLM의 활성값에는 특정 채널에
수십~수백 배 큰 값이 꾸준히 나타나는 것으로 알려져 있습니다(LLM.int8(), SmoothQuant 논문의 출발점).

**해결책**
- **그룹(블록) 양자화**: 텐서를 작은 그룹(예: 128개)으로 나눠 그룹마다 scale. 이상치는 자기 그룹만 망칩니다. INT4 가중치의 표준.
- **채널별 scale**, **이상치는 따로 고정밀로**(LLM.int8()), **이상치를 가중치 쪽으로 옮기기**(SmoothQuant), **중요한 채널 보호**(AWQ),
  **오차를 다른 가중치가 보정하도록 순서대로 양자화**(GPTQ).

### 연습 2 — `my_group_quant_error(x, bits, group)`: 그룹별로 양자화·역양자화한 뒤 평균 절대 오차
"""),
        exercise(r'''
def my_group_quant_error(x, bits, group):
    # TODO: x를 group 크기로 나눠(길이는 group의 배수라고 가정) 각각 my_quantize -> my_dequantize
    raise NotImplementedError
'''),
        test(r'''
x = rng.standard_normal(4096)
x_out = x.copy(); x_out[7] = 200.0                 # 이상치 하나
per_tensor = my_group_quant_error(x_out, 4, 4096)
grouped = my_group_quant_error(x_out, 4, 128)
assert grouped < per_tensor / 5
print(f"연습 2 통과 — 이상치 하나 있을 때 INT4 오차: 텐서 단위 {per_tensor:.3f} vs 128개 그룹 {grouped:.3f}")
'''),
        md(r"""
## 3. 무엇을 양자화하면 무엇이 좋아지나

| 방식 | 줄어드는 것 | 좋아지는 지표 | 예 |
|---|---|---|---|
| **가중치만** (W4A16, W8A16) | 가중치 바이트 | **TPOT**(작은 배치), 메모리 → 더 큰 배치 | GPTQ, AWQ, GGUF |
| **가중치 + 활성값** (W8A8, FP8) | 바이트 + **연산** (INT8/FP8 텐서코어) | prefill, 큰 배치 처리량 | SmoothQuant, FP8(H100) |
| **KV 캐시** (FP8/INT8 KV) | KV 바이트 | **동시 사용자 수 2배**, 긴 문맥 TPOT | vLLM `--kv-cache-dtype fp8` |

Qwen2.5-7B를 INT4로: 가중치 15.2 → 3.8 GB → Orin TPOT 하한 99.6 → 약 25 ms, 3090 Ti 16.4 → 약 4 ms.
(단, 3090 Ti는 b11의 런타임 오버헤드가 그대로 남으면 실측은 49 ms에서 거의 안 줄어듭니다 — **병목이 아닌 곳을 줄이면 소용없다**.)

품질 평가: perplexity(b06), 다운스트림 벤치마크, 그리고 긴 문맥·추론 과제는 양자화에 더 민감하다는 보고가 많습니다.
"평균 벤치마크 점수가 같다"만으로 끝내지 않는 것이 현업 감각입니다.

**다른 압축**: 가지치기(pruning, 2:4 희소성), 지식 증류(distillation, 큰 모델이 작은 모델을 가르침), 작은 모델 자체.

## 4. 학습 메모리 — 파라미터당 16바이트

혼합 정밀도 + Adam 학습에서 파라미터 하나당:

| 항목 | 바이트 |
|---|---|
| BF16 가중치 (계산용) | 2 |
| BF16 기울기 | 2 |
| FP32 마스터 가중치 | 4 |
| Adam m (FP32) | 4 |
| Adam v (FP32) | 4 |
| **합계** | **16** |

7B 모델 = 약 **112 GB** + 활성값(배치·시퀀스 길이에 비례). 추론(15 GB)의 7배 이상입니다. 그래서 학습은 여러 GPU에 나눠야 하고
(b15의 ZeRO/FSDP), 미세조정은 **LoRA**를 씁니다.

**LoRA**: 큰 가중치 W(d_out × d_in)는 얼리고, 옆에 작은 두 행렬 B(d_out × r)·A(r × d_in)만 학습. `W' = W + BA`.
학습 파라미터 = r·(d_in + d_out). r=16이면 원래의 1% 미만. **QLoRA**는 얼린 W를 4비트로 저장해서 메모리를 더 줄입니다.
서빙할 때는 BA를 W에 합치면 추가 비용이 없고, 여러 LoRA를 한 서버에서 바꿔 끼우는 multi-LoRA 서빙도 흔합니다.

### 연습 3
- `my_train_bytes(params)`: 16 × params (활성값 제외)
- `my_lora_params(d_in, d_out, r)`
- `my_lora_fraction(hidden, ffn, layers, r, targets)`: targets는 "q","k","v","o","gate","up","down" 중 일부.
  Qwen2.5-7B 모양(q,o: hidden×hidden, k,v: hidden×512, gate/up: hidden×ffn, down: ffn×hidden)으로 LoRA 파라미터 합 ÷ 7,615,616,512
"""),
        exercise(r'''
def my_train_bytes(params):
    # TODO
    raise NotImplementedError


def my_lora_params(d_in, d_out, r):
    # TODO
    raise NotImplementedError


def my_lora_fraction(hidden, ffn, layers, r, targets, kv_dim=512, total=7_615_616_512):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
assert my_train_bytes(7e9) == 112e9
assert my_lora_params(3584, 3584, 16) == 16 * 7168
f_qv = my_lora_fraction(3584, 18944, 28, 16, ["q", "v"])
f_all = my_lora_fraction(3584, 18944, 28, 16, ["q", "k", "v", "o", "gate", "up", "down"])
assert 0.0005 < f_qv < 0.001 and 0.004 < f_all < 0.006, (f_qv, f_all)
print(f"연습 3 통과 — LoRA r=16: q,v만 {f_qv:.3%}, 전 선형층 {f_all:.2%} of 7.6B")
'''),
        md(r"""
## 면접에서 이걸 어떻게 쓰나

**Q. 4비트 양자화를 하면 왜 빨라지나요?**
> 작은 배치의 디코드는 매 토큰 가중치 전체를 읽는 메모리 바운드 연산이라, 읽을 바이트가 1/4이 되면 하한도 1/4이 됩니다.
> 계산은 보통 다시 FP16으로 풀어서 하므로 연산량이 주는 게 아닙니다. 다만 런타임 오버헤드가 병목이면 효과가 작습니다.

**Q. 7B 모델을 풀 파인튜닝하려면 메모리가 얼마나 필요한가요?**
> 혼합 정밀도 Adam 기준 파라미터당 약 16바이트라 112 GB에 활성값이 더해집니다. 그래서 ZeRO/FSDP로 여러 GPU에 나누거나,
> LoRA로 학습 파라미터를 1% 미만으로 줄이고, QLoRA로 얼린 가중치를 4비트로 저장합니다.
"""),
        md("### 답안"),
        solution(r'''
def my_quantize(x, bits):
    lim = 2 ** (bits - 1) - 1
    scale = np.abs(x).max() / lim
    q = np.clip(np.round(x / scale), -lim, lim).astype(np.int32)
    return q, scale


def my_dequantize(q, scale):
    return q.astype(float) * scale


def my_group_quant_error(x, bits, group):
    errs = []
    for g in x.reshape(-1, group):
        q, s = my_quantize(g, bits)
        errs.append(np.abs(my_dequantize(q, s) - g))
    return float(np.concatenate(errs).mean())


def my_train_bytes(params):
    return 16 * params


def my_lora_params(d_in, d_out, r):
    return r * (d_in + d_out)


def my_lora_fraction(hidden, ffn, layers, r, targets, kv_dim=512, total=7_615_616_512):
    shapes = {"q": (hidden, hidden), "k": (hidden, kv_dim), "v": (hidden, kv_dim), "o": (hidden, hidden),
              "gate": (hidden, ffn), "up": (hidden, ffn), "down": (ffn, hidden)}
    per_layer = sum(my_lora_params(*shapes[t], r) for t in targets)
    return layers * per_layer / total
'''),
    ]
    return write("b14_quantization_training_memory.ipynb", "양자화와 학습 메모리", cells)


# ---------------------------------------------------------------------------
def b15():
    cells = [
        md(r"""
# b15. 분산 — 데이터·텐서·파이프라인 병렬과 통신 비용
""" + HEADER + day_plan(13, "약 2시간 (b14와 같은 날)", [
            "1절: 병렬화 네 가지 (DP, TP, PP, EP)와 각자 무엇을 나누나",
            "2절 + 연습 1: 링 all-reduce 비용",
            "연습 2: 텐서 병렬에서 GPU당 가중치·KV, KV 헤드보다 TP가 크면?",
            "연습 3: 파이프라인 버블",
            "4절 + 연습 4: P/D 분리 시 KV 전송량과 시간",
            "면접 질문 + interview/qa_ai_basics.md 분산 파트",
        ]) + r"""
### 왜 이걸 하나

이 프로젝트는 장비 한 대씩만 썼습니다. 면접관은 거의 반드시 **"여러 GPU로 늘리면 어떻게 되나요?"** 를 묻습니다. 이 질문에
"해 보지 않았습니다"로 끝내지 않고, **무엇이 나뉘고 무엇이 통신되는지** 숫자로 말할 수 있어야 합니다.

---

## 1. 병렬화 네 가지

| 방식 | 무엇을 나누나 | 통신 | 주로 |
|---|---|---|---|
| **데이터 병렬 (DP)** | 데이터(배치). 모델은 복제 | 학습: 기울기 all-reduce (스텝당 1번) | 학습, 서빙 복제(replica) |
| **ZeRO / FSDP** | DP + 옵티마이저 상태·기울기·가중치까지 분할 | all-gather, reduce-scatter | 큰 모델 학습 |
| **텐서 병렬 (TP)** | 층 안의 행렬을 열/행으로 쪼갬 | **레이어마다** all-reduce 2번 | 큰 모델 서빙, 한 노드 안(NVLink) |
| **파이프라인 병렬 (PP)** | 층을 구간으로 나눠 GPU마다 다른 층 | 구간 경계에서 활성값 전달 | 노드 간, 매우 큰 모델 |
| **전문가 병렬 (EP)** | MoE의 전문가를 GPU마다 | all-to-all (토큰을 전문가에게) | MoE (DeepSeek, Mixtral, Qwen-MoE) |

**TP는 통신이 잦아서 NVLink(수백 GB/s) 같은 빠른 연결이 있는 한 노드 안**에서, PP는 통신이 적어서 노드 사이에서 씁니다.

## 2. All-reduce

모든 GPU가 가진 텐서를 더해서 모두가 결과를 갖게 하는 연산. **링 all-reduce**는 GPU N개가 고리를 이뤄 데이터를 N조각으로
나눠 돌리며, 각 GPU가 보내는 양이 `2(N-1)/N × 텐서 크기`입니다 — N이 커져도 GPU당 통신량이 거의 일정(최대 2배)합니다.

```
all-reduce 시간 ≈ 2(N-1)/N × 바이트 / 링크 대역폭  (+ 단계마다 지연)
```

NCCL이 이걸 구현하는 NVIDIA 라이브러리입니다. 학습 DP에서 7B 모델의 BF16 기울기(15 GB)를 all-reduce하면 NVLink 300 GB/s에서도 수십 ms입니다 —
그래서 역전파 계산과 통신을 **겹칩니다**(overlap).

### 연습 1 — `my_ring_allreduce_ms(nbytes, n_gpus, bw)`
"""),
        setup(BOOTSTRAP),
        setup(r"""
import math
import numpy as np
print("준비 완료")
"""),
        exercise(r'''
def my_ring_allreduce_ms(nbytes, n_gpus, bw):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
assert my_ring_allreduce_ms(1e9, 1, 1e9) == 0
assert abs(my_ring_allreduce_ms(15e9, 8, 300e9) - 87.5) < 1e-9
assert my_ring_allreduce_ms(1e9, 64, 1e9) < 2000, "N이 커져도 2배를 넘지 않는다"
print("연습 1 통과 — 7B BF16 기울기 15 GB, 8 GPU, 300 GB/s: 87.5 ms")
'''),
        md(r"""
### 연습 2 — 텐서 병렬의 메모리

TP 크기 t로 나누면 각 GPU는 가중치의 약 1/t을 갖습니다. **KV 캐시는 KV 헤드 단위로 나뉩니다** — 각 GPU가 자기 어텐션 헤드의
K, V만 저장. 그런데 **KV 헤드 수보다 t가 크면** 헤드를 더 쪼갤 수 없어 KV 헤드가 여러 GPU에 **복제**됩니다.
Qwen2.5-7B는 KV 헤드가 4개라 TP=8이면 헤드 하나를 GPU 2개가 같이 들고 있습니다.

- `my_tp_weight_bytes(weight_bytes, tp)`: GPU당 가중치 (균등 분할 가정)
- `my_tp_kv_bpt(layers, n_kv, head_dim, tp, dtype_bytes=2)`: GPU당 KV 바이트/토큰. GPU당 KV 헤드 수 = max(1, n_kv / tp)
"""),
        exercise(r'''
def my_tp_weight_bytes(weight_bytes, tp):
    # TODO
    raise NotImplementedError


def my_tp_kv_bpt(layers, n_kv, head_dim, tp, dtype_bytes=2):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
assert my_tp_weight_bytes(15_231_233_024, 4) == 15_231_233_024 / 4
full = my_tp_kv_bpt(28, 4, 128, 1)
assert full == 57_344
assert my_tp_kv_bpt(28, 4, 128, 4) == full / 4
assert my_tp_kv_bpt(28, 4, 128, 8) == full / 4, "TP=8 > KV 헤드 4: 더 줄지 않고 복제된다"
print("연습 2 통과 — GQA 모델은 KV 헤드 수가 TP 확장의 KV 이득 상한")
'''),
        md(r"""
### 연습 3 — 파이프라인 버블

PP 단계 p개, 마이크로배치 m개(GPipe 방식)이면 각 GPU가 노는 비율(버블)은 `(p-1)/(m+p-1)`입니다. 마이크로배치를 늘리면 줄어듭니다.
추론의 디코드처럼 토큰 하나씩 흐르면 버블이 커서, PP는 서빙에서 처리량용(여러 요청을 흘려보냄)으로 씁니다.
"""),
        exercise(r'''
def my_pp_bubble(p, m):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
assert my_pp_bubble(1, 8) == 0
assert abs(my_pp_bubble(4, 4) - 3 / 7) < 1e-12
assert my_pp_bubble(4, 64) < 0.05
print("연습 3 통과")
'''),
        md(r"""
## 4. Prefill/Decode 분리와 KV 전송

DistServe, Splitwise, Mooncake는 prefill GPU와 decode GPU를 나눕니다. prefill이 만든 **KV 전체를 decode GPU로 보내야** 합니다.
이 프로젝트의 "복원" 계산과 똑같은 식입니다: `시간 = 고정비용 + n × KV/토큰 / 링크 대역폭`. 그래서 KV 크기(GQA, 양자화)와
링크(NVLink, RDMA)가 P/D 분리의 실현 가능성을 정합니다.

### 연습 4 — `my_kv_transfer_ms(n_tokens, bpt, bw, fixed_ms=0.0)`
"""),
        exercise(r'''
def my_kv_transfer_ms(n_tokens, bpt, bw, fixed_ms=0.0):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
rdma = my_kv_transfer_ms(8192, 57_344, 25e9)          # 200 Gb/s RDMA ≈ 25 GB/s
nvl = my_kv_transfer_ms(8192, 57_344, 300e9)
assert abs(rdma - 18.79) < 0.01 and nvl < 2
q3 = my_kv_transfer_ms(8192, 147_456, 25e9)
print(f"연습 4 통과 — 8K 토큰 KV 전송: Qwen2.5-7B RDMA {rdma:.1f} ms / NVLink {nvl:.2f} ms; Qwen3-8B RDMA {q3:.1f} ms")
'''),
        md(r"""
## 현업 메모

- 서빙에서 흔한 구성: **한 노드(8 GPU) 안은 TP, 노드 사이는 복제(DP) 또는 PP**. 큰 MoE는 EP + DP 어텐션.
- TP의 all-reduce는 레이어마다 2번 → 디코드 스텝마다 수십 번의 작은 통신. 작은 메시지는 지연이 지배(b02). TP를 무작정 키우면 오히려 느려집니다.
- NVLink(3세대 600 GB/s, H100 900 GB/s 양방향) vs PCIe(32~64 GB/s). 3090 Ti 여러 장을 PCIe로 TP 하면 통신이 병목입니다.
- **KV 캐시를 고려한 라우팅**: 여러 복제본 중 그 요청의 prefix KV를 가진 곳으로 보내기(SGLang router, Dynamo). 분산에서도 결국 "KV를 어디에 두나"가 질문입니다.

## 면접에서 이걸 어떻게 쓰나

**Q. 텐서 병렬과 파이프라인 병렬의 차이는?**
> TP는 한 층의 행렬을 GPU들이 나눠 계산해서 레이어마다 all-reduce가 필요하므로 NVLink 같은 빠른 연결이 있는 노드 안에서 씁니다.
> PP는 층들을 구간으로 나눠 구간 경계에서만 활성값을 넘기므로 통신이 적지만, 파이프라인이 차고 비는 동안 버블이 생깁니다.

**Q. 이 프로젝트를 여러 GPU로 확장한다면?**
> TP로 늘리면 GPU당 KV가 KV 헤드 단위로 나뉘어 용량이 늘지만, Qwen2.5-7B는 KV 헤드가 4개라 TP 4를 넘으면 KV가 복제됩니다.
> 그래서 용량을 늘리는 더 직접적인 방법은 복제본 간 KV를 공유하는 2차 계층(CPU DRAM, CXL 풀, 원격 KV 스토어)이고, 그때 필요한 게
> 제가 잰 복원 비용과 prefix 인지 라우팅입니다.
"""),
        md("### 답안"),
        solution(r'''
def my_ring_allreduce_ms(nbytes, n_gpus, bw):
    if n_gpus <= 1:
        return 0
    return 2 * (n_gpus - 1) / n_gpus * nbytes / bw * 1e3


def my_tp_weight_bytes(weight_bytes, tp):
    return weight_bytes / tp


def my_tp_kv_bpt(layers, n_kv, head_dim, tp, dtype_bytes=2):
    heads_per_gpu = max(1, n_kv / tp)
    return 2 * layers * heads_per_gpu * head_dim * dtype_bytes


def my_pp_bubble(p, m):
    return (p - 1) / (m + p - 1)


def my_kv_transfer_ms(n_tokens, bpt, bw, fixed_ms=0.0):
    return fixed_ms + n_tokens * bpt / bw * 1e3
'''),
    ]
    return write("b15_distributed_parallelism.ipynb", "분산과 병렬화", cells)


# ---------------------------------------------------------------------------
def b16():
    cells = [
        md(r"""
# b16. 실험 방법론과 재현성, 그리고 내 프로젝트를 말하기
""" + HEADER + day_plan(14, "약 2시간 + 모의면접 4시간", [
            "1~2절 + 연습 1·2: 반복 측정, 중앙값, 변동계수, 부트스트랩 신뢰구간",
            "3절 + 연습 3: 동어반복(tautology) 판별 — '이 비교는 무엇을 검증하나'",
            "4절: 프로젝트 스토리 — 60초, 3분, STAR 에피소드 3개를 소리 내어",
            "모의면접 1: interview/qa_ai_basics.md 무작위 20문항 (녹음)",
            "모의면접 2: interview/qa_project_basics.md + qa_project_advanced.md 무작위 20문항 (녹음)",
            "녹음을 듣고 막힌 문항만 다시 — 마지막 날은 새로운 걸 배우지 않습니다",
        ]) + r"""
### 왜 이걸 하나

2년차와 신입을 가르는 것은 지식의 양보다 **"그 숫자를 믿어도 되는 이유"를 말할 수 있는가**입니다. 이 프로젝트가 강한 지점도
결과 자체보다 측정 방법입니다 — 클럭 고정, 측정 프로토콜 고정, 예측과 실측의 대조, 측정할 수 없는 것을 측정한 척하지 않기.

---

## 1. 반복 측정과 대표값

- 한 번 잰 값은 값이 아닙니다. **반복하고 분포를 봅니다.**
- **중앙값**: 튀는 값(첫 실행, 백그라운드 작업)에 강함. 지연 측정의 기본.
- **변동계수(CV)** = 표준편차 / 평균. 측정이 얼마나 흔들리나. 이 프로젝트의 Orin 대역폭 3라운드는 153.7, 153.0, 147.7 GB/s (CV 약 2%).
  클럭을 고정하기 전에는 훨씬 크게 흔들렸습니다.
- **신뢰구간**: "중앙값 12 ms"보다 "중앙값 12 ms, 95% CI [11.8, 12.3]"이 정보가 많습니다. 분포를 가정하기 어려우면
  **부트스트랩**(표본에서 복원추출을 반복해 통계량의 분포를 만듦)을 씁니다.

### 연습 1·2
- `my_cv(xs)`: 표본 표준편차(ddof=1) / 평균
- `my_bootstrap_ci(xs, n_boot=2000, alpha=0.05, seed=0)`: 중앙값의 부트스트랩 신뢰구간 (lo, hi).
  `rng = np.random.default_rng(seed)`, 매번 `rng.choice(xs, size=len(xs), replace=True)`의 중앙값, 그 분포의 α/2, 1-α/2 분위수.
"""),
        setup(BOOTSTRAP),
        setup(r"""
import numpy as np
ORIN_ROUNDS = [153.7, 153.0, 147.7]     # results/calibration_orin.json read_protocol.rounds_gbps
print("준비 완료")
"""),
        exercise(r'''
def my_cv(xs):
    # TODO
    raise NotImplementedError


def my_bootstrap_ci(xs, n_boot=2000, alpha=0.05, seed=0):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
cv = my_cv(ORIN_ROUNDS)
assert 0.015 < cv < 0.03, cv
rng = np.random.default_rng(3)
lat = list(12 + rng.standard_normal(200) * 0.5) + [80.0, 95.0]   # 튀는 값 2개
lo, hi = my_bootstrap_ci(lat)
assert lo <= np.median(lat) <= hi and hi - lo < 0.5
assert my_bootstrap_ci(lat) == my_bootstrap_ci(lat), "시드가 같으면 결과가 같아야 재현 가능"
print(f"연습 1·2 통과 — Orin 대역폭 CV {cv:.1%}; 지연 중앙값 {np.median(lat):.2f} ms, 95% CI [{lo:.2f}, {hi:.2f}]")
'''),
        md(r"""
## 2. 측정 위생 체크리스트 (이 프로젝트가 실제로 한 것)

1. **환경 기록**: GPU, 드라이버, 라이브러리 버전, 클럭, 전원 모드 → `results/env_orin.csv`
2. **클럭 고정**: `jetson_clocks` (DVFS 제거)
3. **워밍업 + 반복 + 중앙값**: 20 / 100 / 3라운드 (D-14)
4. **측정 방법이 모델링 대상과 같은 접근 패턴인가**: 대역폭을 "버퍼 합산"이 아니라 디코드가 실제로 하는 GEMV로.
   합산 커널은 3090 Ti에서는 1% 차이였지만 Orin에서는 55% 과소평가였습니다. **장비 한 대로는 안 보이는 오차**였습니다.
5. **예측 = 실측 대조**: KV 바이트/토큰과 가중치 바이트를 `past_key_values`와 실제 텐서에서 직접 재서 공식과 비교(오차 0).
6. **페이지 캐시 제거**: NVMe 읽기를 잴 때 `fsync` + `posix_fadvise(DONTNEED)`.
7. **결과 파일을 덮어쓰지 않기**: 장비별 파일 이름(`calibration_orin.json`), 커밋된 결과는 건드리지 않음.
8. **릴리스 게이트**: 테스트·노트북 답안·데모·문서·PDF 8종 검사가 통과해야 push.

## 3. 그 비교는 무엇을 검증하나 — 동어반복 피하기

"Orin의 TPOT 하한은 3090 Ti의 6.1배이고, 대역폭 비도 6.1배다. 모델이 맞았다!" — **틀린 주장입니다.** 하한 = 가중치 / 대역폭이므로
두 하한의 비는 가중치가 무엇이든 **항상** 대역폭 비입니다. 아무것도 검증하지 않습니다.

### 연습 3 — `my_floor_ratio(weight_bytes, bw_a, bw_b)`: 장비 b의 하한 / 장비 a의 하한
가중치를 아무리 바꿔도 결과가 같다는 것을 테스트가 확인합니다. 진짜 검증은 **실측 / 하한**입니다(b10).
"""),
        exercise(r'''
def my_floor_ratio(weight_bytes, bw_a, bw_b):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
rs = {my_floor_ratio(w, 930.4e9, 153.0e9) for w in (1e9, 15_231_233_024, 1e12)}
assert len({round(r, 9) for r in rs}) == 1, "가중치와 무관 = 동어반복"
assert abs(rs.pop() - 930.4 / 153.0) < 1e-9
print("연습 3 통과 — 하한끼리의 비는 대역폭 비일 뿐입니다. 검증은 '실측 ÷ 하한'으로 하세요.")
'''),
        md(r"""
## 4. 프로젝트를 말하기

### 60초 버전 (외우세요)

> LLM 추론에서 KV 캐시가 연산이 아니라 **메모리 용량** 문제라는 것을 실제 서비스 trace로 정량화한 프로젝트입니다.
> Mooncake trace로 재사용 구조를 분석하고, 블록 단위·접두사 연속 2계층 캐시 시뮬레이터와 해석적 시간 모델을 만든 뒤,
> 성격이 정반대인 두 장비 — RTX 3090 Ti와 통합 메모리 Jetson AGX Orin — 에서 실측으로 보정했습니다.
> KV 바이트/토큰은 두 장비 모두 예측과 오차 0이었고, 실제 KV 텐서로 만든 계층 캐시에서 복원 시간 예측 오차는 2.5%였습니다.
> 결론은 2차 계층의 효과가 대역폭이 아니라 **용량**에서 나온다는 것이고, Orin에 NVMe 계층을 붙여 GPU 한 장 너머의 용량 구간까지
> 실측해서 재사용률 12.2%→19.4%, TTFT 1.43배를 확인했습니다.

### 3분 버전의 뼈대
1. **문제** (30초): 토큰당 KV 56~144 KiB, 24 GB에 동시 5명. 재사용은 있는데 담을 곳이 없다.
2. **방법** (60초): trace → 시뮬레이터(두 규칙: 접두사 연속, 블록 단위) → 시간 모델 → 실측 보정(hwbench) → 메커니즘 실측(kvexp) → 엔진 실측(vLLM).
3. **결과** (60초): 무릎점 TB 단위, 8배 vs 64배 2차 계층, 6.3배, 두 장비의 반대 병목, NVMe 1.43배.
4. **한계와 다음** (30초): 소비자 장비, HF eager 런타임, 엔진 레벨 offload 미측정 → 다음은 네이티브 Linux vLLM offload, nsys로 오버헤드 분해.

### STAR 에피소드 3개 (상황 Situation · 과제 Task · 행동 Action · 결과 Result)

**① 측정 방법이 장비를 탔다**
- S: Orin 대역폭이 스펙의 34%(70 GB/s)로 나왔다. T: 장비 문제인가 측정 문제인가 가려야 했다.
- A: 클럭을 고정하고, 커널을 바꿔 가며(합산, 복사, GEMV) 쟀다. 디코드가 실제로 하는 GEMV 패턴이 153 GB/s를 냈다.
  두 장비 모두 같은 프로토콜로 다시 쟀다.
- R: 합산 커널은 3090 Ti에서 1% 차이, Orin에서 55% 과소평가. 측정은 모델링 대상의 접근 패턴과 같아야 한다는 원칙을 결정 기록(D-14)으로 남김.

**② 맞는 숫자로 틀린 말을 하지 않기**
- S: 3090 Ti 디코드 실측이 바이트 하한의 6.5배(Qwen3-8B). T: 시간 모델에 어떻게 반영할까.
- A: 이걸 대역폭 효율 0.15로 적으면 숫자는 맞지만 원인을 GPU에 돌리게 된다. 대역폭은 마이크로벤치에서, 런타임 비용은 별도 항으로 분리했다.
- R: 두 번째 장비에서 같은 런타임이 하한에 붙는 것(0.94배)을 확인 → 분리가 옳았다는 실측 근거.

**③ 막힌 것은 막혔다고 쓰고, 메커니즘을 직접 잰다**
- S: vLLM이 Windows 미지원, WSL은 관리자 승인 필요. T: 실측 없이 시뮬레이션만 낼 것인가.
- A: 검증 대상이 vLLM이 아니라 메커니즘임에 집중해 HF forward 주위에 블록 단위 2계층 KV 캐시를 직접 구현. 이후 Orin에선 NVMe 계층 추가.
- R: 복원 모델 오차 2.5%, 에이전트 TTFT 6.3배, 시뮬레이터 재사용률이 실측과 정확히 일치. 엔진 레벨 offload는 "미측정"으로 명시.

### 답변 습관
- **숫자 + 출처**: "실측으로", "시뮬레이션으로", "추정으로"를 붙여 말하기.
- **모르면**: "직접 재 보진 않았지만, 이렇게 추론합니다 — 확인하려면 이걸 재겠습니다." 지어내지 않기.
- **한계를 먼저**: 소비자 장비, eager 런타임. 면접관이 찾기 전에 말하면 신뢰가 오릅니다.
"""),
        md("### 답안"),
        solution(r'''
def my_cv(xs):
    xs = np.asarray(xs, dtype=float)
    return float(xs.std(ddof=1) / xs.mean())


def my_bootstrap_ci(xs, n_boot=2000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    xs = np.asarray(xs, dtype=float)
    meds = [np.median(rng.choice(xs, size=len(xs), replace=True)) for _ in range(n_boot)]
    return float(np.quantile(meds, alpha / 2)), float(np.quantile(meds, 1 - alpha / 2))


def my_floor_ratio(weight_bytes, bw_a, bw_b):
    return (weight_bytes / bw_b) / (weight_bytes / bw_a)
'''),
    ]
    return write("b16_methodology_and_story.ipynb", "실험 방법론과 프로젝트 말하기", cells)
