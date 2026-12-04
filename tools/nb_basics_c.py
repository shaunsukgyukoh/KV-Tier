"""Basics b09-b12: KV 메모리와 PagedAttention / 성능 모델 / GPU 프로그래밍 / 서빙 시스템."""

from __future__ import annotations

from nb_basics_a import day_plan
from nbkit import BOOTSTRAP, HEADER, exercise, md, setup, solution, test, write


# ---------------------------------------------------------------------------
def b09():
    cells = [
        md(r"""
# b09. KV 캐시 메모리 산수와 PagedAttention
""" + HEADER + day_plan(9, "약 2.5시간", [
            "1절 + 연습 1: 모델별 KV 바이트/토큰 (손으로 5개 모델)",
            "연습 2: 이 GPU에 동시 몇 명? (3090 Ti, Orin, H100)",
            "2절 + 연습 3: 연속 할당의 낭비 vs 페이지 단위 할당",
            "연습 4: 블록 할당기와 블록 해시 체인 (prefix caching의 실제 구현 방식)",
            "심화: notebooks/01_kv_cache_math.ipynb 풀기",
            "면접 질문 + PagedAttention 논문 초록·그림 1~3 읽기",
        ]) + r"""
### 왜 이걸 하나

면접에서 가장 확실하게 점수를 따는 곳입니다. "Llama-3-70B에 8K 문맥이면 사용자 한 명의 KV가 얼마나 되나요?"를
**암산으로** 답하면 그 뒤 대화의 주도권이 넘어옵니다. 그리고 vLLM을 만든 아이디어(PagedAttention)가 운영체제의
가상 메모리와 같은 발상이라는 걸 설명할 수 있으면 "시스템을 이해하는 사람"으로 보입니다.

---

## 1. 공식과 모델별 숫자

```
KV 바이트/토큰 = 2 (K와 V) × 레이어 × KV 헤드 × head_dim × 원소 바이트
```

| 모델 | 레이어 | KV 헤드 | head_dim | BF16 KV/토큰 | 8K 토큰 한 명 |
|---|---|---|---|---|---|
| Qwen2.5-7B | 28 | 4 | 128 | **56 KiB** | 0.44 GiB |
| Qwen3-8B | 36 | 8 | 128 | **144 KiB** | 1.13 GiB |
| Llama-3-8B | 32 | 8 | 128 | 128 KiB | 1.0 GiB |
| Llama-3-70B | 80 | 8 | 128 | 320 KiB | 2.5 GiB |
| (가상) 7B를 MHA로 | 32 | 32 | 128 | 512 KiB | 4.0 GiB |

GQA가 없었다면 KV가 4~8배였습니다. **모델 아키텍처 결정이 곧 서빙 비용 결정**입니다.

### 연습 1·2
- `my_kv_bpt(layers, n_kv, head_dim, dtype_bytes=2)`
- `my_max_users(vram_bytes, weight_bytes, bpt, ctx_tokens, reserve_frac=0.08)`: 가중치와 예비분을 빼고 남은 공간에
  `ctx_tokens` 길이 사용자가 몇 명 들어가나(내림, 음수면 0).
"""),
        setup(BOOTSTRAP),
        setup(r"""
import math
import numpy as np
KiB, MiB, GiB = 1024, 1024**2, 1024**3
W_QWEN25_7B = 15_231_233_024    # 두 장비에서 실측한 가중치 바이트
print("준비 완료")
"""),
        exercise(r'''
def my_kv_bpt(layers, n_kv, head_dim, dtype_bytes=2):
    # TODO
    raise NotImplementedError


def my_max_users(vram_bytes, weight_bytes, bpt, ctx_tokens, reserve_frac=0.08):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
assert my_kv_bpt(28, 4, 128) == 57_344
assert my_kv_bpt(80, 8, 128) == 327_680, "Llama-3-70B 320 KiB"
assert my_kv_bpt(36, 8, 128, 1) == 73_728, "FP8 KV는 절반"
u_3090 = my_max_users(24 * GiB, W_QWEN25_7B, 57_344, 8192)
u_h100 = my_max_users(80 * GiB, W_QWEN25_7B, 57_344, 8192)
assert u_3090 == 18 and u_h100 == 135, (u_3090, u_h100)
assert my_max_users(16 * GiB, W_QWEN25_7B, 57_344, 32768) == 0, "16GB 카드엔 7B BF16 + 32K 사용자 한 명도 못 들어감"
print(f"연습 1·2 통과 — Qwen2.5-7B, 8K 문맥: 3090 Ti {u_3090}명, H100 {u_h100}명")
'''),
        md(r"""
## 2. 연속 할당의 낭비와 PagedAttention

초기 서빙 시스템은 요청마다 **최대 길이만큼 연속된 메모리**를 미리 잡았습니다. 실제로 얼마나 생성할지 모르니까요.
결과: 대부분이 비어 있는 예약 공간. PagedAttention 논문(vLLM, SOSP'23)은 기존 시스템에서 KV 메모리의
**60~80%가 낭비**되고 있었다고 보고했습니다.

**PagedAttention = 운영체제의 가상 메모리를 KV 캐시에 적용한 것**
- KV를 고정 크기 **블록(페이지)** 으로 나눔 (vLLM 기본 16토큰, Mooncake trace는 512토큰 단위 해시)
- 요청마다 **블록 테이블**(논리 블록 → 물리 블록)을 유지. 물리 블록은 메모리 어디에 있어도 됨
- 필요할 때 한 블록씩 할당 → 낭비는 **마지막 블록의 빈 칸뿐**(내부 단편화)
- 같은 내용의 블록은 **여러 요청이 공유** (참조 카운트, copy-on-write) → prefix caching, 병렬 샘플링

| | 연속 할당 | 페이지 할당 |
|---|---|---|
| 낭비 | 최대 길이 - 실제 길이 (외부 + 내부) | 요청당 최대 (블록 - 1) 토큰 |
| 공유 | 불가 | 블록 단위로 가능 |
| 비용 | 단순한 커널 | 어텐션 커널이 블록 테이블을 따라가야 함 |

**블록 크기 트레이드오프**: 작으면 낭비가 적고 공유가 잘게 되지만, 테이블이 커지고 **전송 효율이 나빠집니다**
(b02: 64 KiB 전송은 링크의 16%). 이 프로젝트가 "KV 블록 크기는 재사용 입도뿐 아니라 전송 효율의 문제"라고 한 이유입니다.

### 연습 3 — 낭비 비교
- `my_contiguous_waste(lens, max_len)`: Σ (max_len - L) 토큰
- `my_paged_waste(lens, block)`: Σ (ceil(L/block)·block - L) 토큰
"""),
        exercise(r'''
def my_contiguous_waste(lens, max_len):
    # TODO
    raise NotImplementedError


def my_paged_waste(lens, block):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
lens = [100, 2000, 350, 4096, 17]
assert my_contiguous_waste(lens, 4096) == 5 * 4096 - sum(lens)
assert my_paged_waste(lens, 16) == (112 - 100) + 0 + (352 - 350) + 0 + (32 - 17)
used = sum(lens)
c = my_contiguous_waste(lens, 4096) / (used + my_contiguous_waste(lens, 4096))
p = my_paged_waste(lens, 16) / (used + my_paged_waste(lens, 16))
assert c > 0.5 and p < 0.01
print(f"연습 3 통과 — 연속 할당 낭비 {c:.0%}, 16토큰 페이지 낭비 {p:.2%}")
'''),
        md(r"""
### 연습 4 — 블록 할당기와 해시 체인

**할당기** `my_allocate(lens, num_blocks, block)`: 빈 블록 목록 `list(range(num_blocks))`의 앞에서부터 꺼내
요청마다 `ceil(L/block)`개를 줍니다. 반환은 요청별 블록 ID 리스트. 모자라면 `MemoryError`.

**해시 체인** `my_block_hashes(tokens, block)`: 꽉 찬 블록마다 `h_i = hash((h_{i-1}, tuple(블록의 토큰)))`,
`h_{-1} = None`. 꼬리의 덜 찬 블록은 해시하지 않습니다.

왜 체인인가: 블록 i의 KV는 **그 앞의 모든 토큰**에 의존합니다(어텐션이 앞을 보니까). 그래서 내용이 같아도 앞부분이
다르면 다른 블록입니다. 해시에 이전 해시를 넣으면 이 성질이 자동으로 지켜집니다 — vLLM의 prefix caching이 실제로
이렇게 하고, Mooncake trace의 `hash_ids`도 이 방식입니다. 그리고 이 성질 때문에 **재사용은 접두사 연속**입니다(b13).
"""),
        exercise(r'''
def my_allocate(lens, num_blocks, block):
    # TODO
    raise NotImplementedError


def my_block_hashes(tokens, block):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
tables = my_allocate([30, 16, 1], num_blocks=6, block=16)
assert [len(t) for t in tables] == [2, 1, 1]
flat = [b for t in tables for b in t]
assert len(flat) == len(set(flat)), "같은 물리 블록을 두 요청에 주면 안 됩니다"
try:
    my_allocate([100], num_blocks=6, block=16); raise AssertionError("7블록이 필요한데 6개뿐")
except MemoryError:
    pass
sys_prompt = list(range(100, 132))                  # 32토큰 = 2블록
a = my_block_hashes(sys_prompt + [1, 2, 3, 4] * 4 + [9], 16)
b = my_block_hashes(sys_prompt + [5, 6, 7, 8] * 4, 16)
assert len(a) == 3 and len(b) == 3, "꼬리 1토큰은 해시하지 않는다"
assert a[:2] == b[:2] and a[2] != b[2], "공통 시스템 프롬프트 2블록은 공유된다"
c = my_block_hashes([0] + sys_prompt[1:] + [5, 6, 7, 8] * 4, 16)
assert all(x != y for x, y in zip(b, c)), "첫 토큰이 다르면 뒤의 모든 블록이 달라진다"
print("연습 4 통과 — 해시 체인이 '앞이 다르면 뒤도 다르다'를 보장합니다")
'''),
        md(r"""
## 현업 메모

- vLLM 기동 시 로그의 `# GPU blocks: N`이 KV 용량입니다. `--gpu-memory-utilization`(비율) 또는
  `--kv-cache-memory-bytes`(바이트로 고정)로 정합니다. 이 프로젝트는 재현성을 위해 후자를 썼습니다(D-05).
- 블록이 모자라면 엔진은 요청을 **선점(preemption)** 합니다 — KV를 버리고 나중에 다시 계산(recompute)하거나 CPU로
  내립니다(swap). 둘 다 지연을 만듭니다. KV 용량 부족이 곧 꼬리 지연(p99)이 되는 경로입니다.
- **KV 양자화**(FP8 KV)는 용량을 2배로, 디코드 읽기량을 절반으로 만듭니다. Hopper(H100) 이후는 FP8 하드웨어 지원이 있고,
  Ampere(3090 Ti)는 지원이 제한적입니다(D-08).
- 긴 문맥 서비스에서는 KV가 가중치보다 커집니다. Llama-3-70B에 128K 문맥 한 명 = 40 GiB.

## 면접에서 이걸 어떻게 쓰나

**Q. PagedAttention을 설명해 주세요.**
> 운영체제의 가상 메모리처럼 KV 캐시를 고정 크기 블록으로 나누고 요청마다 블록 테이블로 관리합니다. 최대 길이를 미리 연속으로
> 예약하지 않으니 낭비가 마지막 블록의 빈 칸으로 줄고, 같은 접두사 블록을 여러 요청이 공유할 수 있습니다. 대신 어텐션 커널이
> 블록 테이블을 따라 흩어진 메모리를 읽어야 합니다.

**Q. 왜 prefix 재사용은 블록의 해시에 이전 블록의 해시를 포함하나요?**
> 어떤 블록의 K·V는 그 앞의 모든 토큰에 의존하기 때문입니다. 내용이 같아도 앞 문맥이 다르면 값이 달라서 공유하면 안 됩니다.
> 해시 체인이 이걸 보장하고, 그 결과 재사용은 항상 접두사가 연속으로 일치하는 데까지만 됩니다.
"""),
        md("### 답안"),
        solution(r'''
def my_kv_bpt(layers, n_kv, head_dim, dtype_bytes=2):
    return 2 * layers * n_kv * head_dim * dtype_bytes


def my_max_users(vram_bytes, weight_bytes, bpt, ctx_tokens, reserve_frac=0.08):
    room = vram_bytes * (1 - reserve_frac) - weight_bytes
    return max(0, int(room // (bpt * ctx_tokens)))


def my_contiguous_waste(lens, max_len):
    return sum(max_len - L for L in lens)


def my_paged_waste(lens, block):
    return sum(math.ceil(L / block) * block - L for L in lens)


def my_allocate(lens, num_blocks, block):
    free = list(range(num_blocks))
    tables = []
    for L in lens:
        need = math.ceil(L / block)
        if need > len(free):
            raise MemoryError(f"need {need} blocks, {len(free)} free")
        tables.append(free[:need])
        free = free[need:]
    return tables


def my_block_hashes(tokens, block):
    out, prev = [], None
    for i in range(len(tokens) // block):
        prev = hash((prev, tuple(tokens[i * block:(i + 1) * block])))
        out.append(prev)
    return out
'''),
    ]
    return write("b09_kv_memory_paged_attention.ipynb", "KV 메모리와 PagedAttention", cells)


# ---------------------------------------------------------------------------
def b10():
    cells = [
        md(r"""
# b10. 성능 모델 — Roofline, prefill과 decode, 그리고 두 장비의 실측
""" + HEADER + day_plan(10, "약 3시간", [
            "1~2절: 산술 강도와 roofline (그래프를 직접 그려 보기)",
            "연습 1·2: ridge point, 디코드의 강도와 배치의 효과",
            "3절 + 연습 3: TPOT 하한과 MBU — 3090 Ti와 Orin 실측으로",
            "4절 + 연습 4: prefill 효율 — 두 장비가 같은 이야기를 하는가",
            "심화: notebooks/03_roofline_prefill_decode.ipynb",
            "면접: '같은 런타임, 반대의 병목'을 3분 안에 설명하기 (이 프로젝트의 핵심 에피소드)",
        ]) + r"""
### 왜 이걸 하나

이 노트북은 포트폴리오 6면("두 번째 장비로 다시 쟀다")을 **직접 계산으로 재현**합니다. 면접관이 "디코드가 메모리
바운드라는 걸 어떻게 아나요?"라고 물으면, 교과서 답("GEMV라서")에 더해 **"두 장비에서 쟀더니 한쪽은 하한에 붙고
한쪽은 3배 떨어져 있었고, 그 차이가 런타임 오버헤드였습니다"** 라고 답할 수 있게 됩니다.

---

## 1. Roofline 모델

어떤 연산이 낼 수 있는 최대 성능은 둘 중 작은 쪽입니다.

```
달성 가능 FLOPS = min( 최대 연산 성능,  산술 강도 × 메모리 대역폭 )
```

- 산술 강도 I = FLOPs ÷ 메모리에서 읽고 쓴 바이트 (b03)
- **Ridge point** = 최대 연산 ÷ 대역폭. I가 이보다 작으면 **메모리 바운드**, 크면 **연산 바운드**.

| 장비 | FP16 실측 | 대역폭 실측 | Ridge point |
|---|---|---|---|
| RTX 3090 Ti | 80.6 TFLOPS | 930 GB/s | ~87 FLOP/B |
| Jetson AGX Orin | 21.4 TFLOPS | 153 GB/s | ~140 FLOP/B |
| H100 SXM (스펙) | ~990 TFLOPS | 3,350 GB/s | ~295 FLOP/B |

장비가 좋아질수록 ridge point가 **올라갑니다** — 연산은 메모리보다 빨리 좋아지기 때문입니다("memory wall").
그래서 디코드는 세대가 바뀔수록 더 심하게 메모리 바운드가 됩니다. HBM이 AI 칩의 핵심 부품인 이유입니다.

### 연습 1
"""),
        setup(BOOTSTRAP),
        setup(r"""
import numpy as np
PARAMS = 7_615_616_512           # Qwen2.5-7B
WBYTES = 15_231_233_024          # 실측 가중치 바이트 (두 장비 동일)
DEV = {   # 실측 (results/pair_3090ti_*.json, results/calibration_orin.json)
    "3090ti": dict(flops=80.6e12, bw=930.4e9, bw_spec=1008e9, tpot_ms=49.456,
                   prefill_ms={512: 132.6, 1024: 253.84}),
    "orin":   dict(flops=21.4e12, bw=153.0e9, bw_spec=204.8e9, tpot_ms=93.39,
                   prefill_ms={512: 516.95, 1024: 860.29}),
}
print("두 장비 실측값 로드")
"""),
        exercise(r'''
def my_ridge(peak_flops, bw):
    # TODO
    raise NotImplementedError


def my_attainable(intensity, peak_flops, bw):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
r = my_ridge(DEV["3090ti"]["flops"], DEV["3090ti"]["bw"])
assert 85 < r < 89
assert my_attainable(1.0, 80.6e12, 930.4e9) == 930.4e9, "강도 1이면 대역폭만큼만"
assert my_attainable(1000, 80.6e12, 930.4e9) == 80.6e12, "강도가 크면 연산 한계"
print(f"연습 1 통과 — 3090 Ti ridge {r:.0f}, Orin ridge {my_ridge(21.4e12, 153e9):.0f} FLOP/B")
'''),
        md(r"""
## 2. 디코드의 산술 강도와 배치

디코드 한 스텝(배치 B, 즉 사용자 B명의 토큰을 하나씩):
- FLOPs ≈ 2 × 파라미터 × B
- 바이트 ≈ 가중치 전체 (한 번 읽어 B명이 공유) + **B명 각자의 KV 전체**

```
I_decode ≈ 2·N·B / (2·N + KV_total)     → KV가 작으면 ≈ B
```

배치 1이면 강도 ≈ 1 → 3090 Ti의 ridge 87에 한참 못 미침 → 연산기의 99%가 놀고 있음. **배치를 키우면 가중치 읽기를
여러 사용자가 나눠 써서** 강도가 올라갑니다. 그래서 서빙은 배치를 키우려 하고, 배치를 키우려면 KV를 담을 **메모리 용량**이
필요합니다. 그런데 KV도 사용자마다 따로 읽어야 하므로, 문맥이 길면 배치를 키워도 강도가 덜 오릅니다.

### 연습 2 — `my_decode_intensity(params, batch, kv_bytes_total, dtype_bytes=2)`
"""),
        exercise(r'''
def my_decode_intensity(params, batch, kv_bytes_total, dtype_bytes=2):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
assert abs(my_decode_intensity(PARAMS, 1, 0) - 1.0) < 1e-12
assert abs(my_decode_intensity(PARAMS, 64, 0) - 64) < 1e-9
long_ctx = 64 * 32_000 * 57_344          # 64명 × 32K 토큰의 KV
i = my_decode_intensity(PARAMS, 64, long_ctx)
assert 5 < i < 15, i
print(f"연습 2 통과 — 배치 64, 짧은 문맥: 강도 64 / 32K 문맥: {i:.1f} (KV가 강도를 깎는다)")
'''),
        md(r"""
## 3. TPOT 하한과 MBU — 두 장비를 비교하기

배치 1, 짧은 문맥이면 디코드 한 토큰은 **가중치 전체를 한 번 읽는 시간**보다 빠를 수 없습니다.

```
TPOT 하한 = (가중치 바이트 + KV 바이트) / 대역폭
MBU (Model Bandwidth Utilization) = 실제 읽은 바이트 / TPOT / 스펙 대역폭
```

MBU는 디코드의 "효율" 지표입니다(연산 쪽은 MFU). 잘 만든 서빙 엔진은 배치 1에서 MBU 60~80%를 냅니다.

### 연습 3
- `my_tpot_floor_ms(weight_bytes, kv_bytes, bw)`
- `my_mbu(bytes_per_step, tpot_ms, peak_bw)`
- `my_bound(measured_ms, floor_ms, tol=1.25)`: 실측이 하한의 tol배 이내면 `"bandwidth"`, 아니면 `"overhead"`
"""),
        exercise(r'''
def my_tpot_floor_ms(weight_bytes, kv_bytes, bw):
    # TODO
    raise NotImplementedError


def my_mbu(bytes_per_step, tpot_ms, peak_bw):
    # TODO
    raise NotImplementedError


def my_bound(measured_ms, floor_ms, tol=1.25):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
rows = {}
for k, d in DEV.items():
    floor = my_tpot_floor_ms(WBYTES, 0, d["bw"])
    rows[k] = (floor, d["tpot_ms"] / floor, my_mbu(WBYTES, d["tpot_ms"], d["bw_spec"]),
               my_bound(d["tpot_ms"], floor))
assert abs(rows["3090ti"][0] - 16.37) < 0.01 and abs(rows["orin"][0] - 99.55) < 0.05
assert rows["3090ti"][3] == "overhead" and rows["orin"][3] == "bandwidth"
assert 0.29 < rows["3090ti"][2] < 0.32 and 0.78 < rows["orin"][2] < 0.81
ratio_floor = rows["orin"][0] / rows["3090ti"][0]
ratio_meas = DEV["orin"]["tpot_ms"] / DEV["3090ti"]["tpot_ms"]
print("연습 3 통과")
for k, (f, r, m, b) in rows.items():
    print(f"  {k:7s} 하한 {f:6.1f} ms  실측/하한 {r:4.2f}x  MBU {m:4.0%}  -> {b}")
print(f"  하한 비 {ratio_floor:.1f}x (= 대역폭 비, 정의상)  vs  실측 비 {ratio_meas:.1f}x")
'''),
        md(r"""
### 결과를 읽는 법 — 이 프로젝트의 핵심 에피소드

- **하한의 비(6.1배)는 아무것도 검증하지 않습니다.** 대역폭을 넣어 계산했으니 대역폭 비가 나오는 게 당연합니다
  (동어반복, tautology). 면접에서 이걸 먼저 말하면 "측정을 아는 사람"으로 보입니다.
- **검증은 "실측이 하한에서 얼마나 떨어져 있나"로 합니다.** Orin은 0.94배 — 하한에 붙어 있음 → 대역폭 바운드.
  3090 Ti는 3.02배 — 대역폭의 1/3만 씀 → 나머지는 **런타임 오버헤드**(파이썬에서 레이어마다 커널을 띄우는 비용, b11).
- Orin이 하한보다 **빠르게** 나온 이유: 하한에 쓴 153 GB/s가 보수적인 마이크로벤치 값이기 때문입니다. 실제 모델은
  약 163 GB/s로 가중치를 읽었습니다. "측정값도 모델이다"라는 겸손이 필요한 지점입니다.
- 그래서 이 프로젝트의 시간 모델은 `TPOT = 바이트/(대역폭·bw_eff) + decode_overhead_ms`로 **둘을 분리**합니다.
  하나로 뭉쳐 "3090 Ti의 대역폭 효율은 0.33"이라고 적으면 숫자는 맞지만 원인을 GPU에 뒤집어씌우는 거짓말이 됩니다(D-11).

## 4. Prefill은 연산을 따르는가

```
prefill 시간 ≈ 2 × 파라미터 × 토큰 수 / (최대 연산 × 효율)
```

(어텐션 항은 짧은 프롬프트에서 작아 생략합니다.)

### 연습 4 — `my_implied_eff(params, tokens, ms, peak_flops)`: 실측 시간에서 역산한 연산 효율
"""),
        exercise(r'''
def my_implied_eff(params, tokens, ms, peak_flops):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
effs = {k: [my_implied_eff(PARAMS, n, ms, d["flops"]) for n, ms in d["prefill_ms"].items()]
        for k, d in DEV.items()}
for k, e in effs.items():
    assert all(0.6 < x < 0.9 for x in e), (k, e)
r512 = DEV["orin"]["prefill_ms"][512] / DEV["3090ti"]["prefill_ms"][512]
r_gemm = DEV["3090ti"]["flops"] / DEV["orin"]["flops"]
assert abs(r512 - r_gemm) / r_gemm < 0.1
print("연습 4 통과 — prefill 효율:", {k: [round(x, 2) for x in v] for k, v in effs.items()})
print(f"  prefill 512 시간 비 {r512:.2f}x  vs  GEMM 비 {r_gemm:.2f}x  -> prefill은 연산 바운드")
'''),
        md(r"""
두 장비 모두 실측 GEMM 성능의 약 70%로 prefill을 돌렸고, 시간 비(3.9배)가 연산 비(3.8배)와 겹칩니다.
**prefill은 연산, decode는 (런타임이 방해하지 않으면) 대역폭** — 교과서의 설명이 성격이 정반대인 두 장비에서 실측으로
확인됐습니다. 이것이 "장비 1대"라는 포트폴리오의 약점을 메운 방법입니다.

## 현업 메모

- **MFU**(Model FLOPs Utilization)는 학습·prefill의 효율 지표, **MBU**는 디코드의 효율 지표.
  대형 학습의 MFU는 보통 30~55%.
- 긴 문맥 디코드는 KV 읽기가 가중치 읽기를 넘어섭니다. Qwen2.5-7B는 문맥 약 26만 토큰에서 KV(56 KiB × 265K ≈ 15 GB)가
  가중치와 같아집니다. Qwen3-8B는 약 10만 토큰. GQA·KV 양자화·MLA가 이 지점을 뒤로 미룹니다.
- **Speculative decoding**은 작은 모델이 여러 토큰을 추측하고 큰 모델이 한 번에 검증해서, 디코드를 강도가 높은 연산으로
  바꾸는 기법입니다. 메모리 바운드에서 노는 연산기를 활용하는 아이디어입니다.

## 면접에서 이걸 어떻게 쓰나

**Q. 디코드가 메모리 바운드라는 걸 어떻게 확인했나요?**
> 바이트 하한(가중치 바이트 / 실측 대역폭)과 실측 TPOT을 비교했습니다. Jetson Orin은 실측이 하한의 0.94배로 하한에 붙어서
> 대역폭 바운드였고, 3090 Ti는 3.02배로 대역폭의 3분의 1만 써서 런타임 오버헤드 바운드였습니다. 장비 간 하한의 비는 정의상
> 대역폭 비라서 검증이 되지 않기 때문에, 실측 대 하한을 봤습니다.

**Q. 배치를 키우면 왜 처리량이 오르나요?**
> 디코드 한 스텝에서 가중치를 한 번 읽어 배치의 모든 사용자가 공유하므로 산술 강도가 배치 크기만큼 오릅니다.
> 대신 사용자마다 KV를 따로 읽어야 해서 문맥이 길면 효과가 줄고, 배치를 담을 KV 용량이 필요합니다.
"""),
        md("### 답안"),
        solution(r'''
def my_ridge(peak_flops, bw):
    return peak_flops / bw


def my_attainable(intensity, peak_flops, bw):
    return min(peak_flops, intensity * bw)


def my_decode_intensity(params, batch, kv_bytes_total, dtype_bytes=2):
    return 2 * params * batch / (params * dtype_bytes + kv_bytes_total)


def my_tpot_floor_ms(weight_bytes, kv_bytes, bw):
    return (weight_bytes + kv_bytes) / bw * 1e3


def my_mbu(bytes_per_step, tpot_ms, peak_bw):
    return bytes_per_step / (tpot_ms / 1e3) / peak_bw


def my_bound(measured_ms, floor_ms, tol=1.25):
    return "bandwidth" if measured_ms <= tol * floor_ms else "overhead"


def my_implied_eff(params, tokens, ms, peak_flops):
    return 2 * params * tokens / (ms / 1e3) / peak_flops
'''),
    ]
    return write("b10_performance_roofline.ipynb", "성능 모델과 roofline", cells)


# ---------------------------------------------------------------------------
def b11():
    cells = [
        md(r"""
# b11. GPU 프로그래밍 모델과 프로파일링 — "왜 3090 Ti는 하한의 3배였나"
""" + HEADER + day_plan(11, "약 2.5시간 (b12와 같은 날 해도 됩니다)", [
            "1절: CUDA 실행 모델 — 그리드, 블록, 워프, 커널",
            "2절 + 연습 1: 메모리 병합(coalescing) — 같은 바이트, 32배 다른 비용",
            "3절 + 연습 2: 커널 실행 오버헤드와 CPU 바운드, CUDA 그래프",
            "4절 + 연습 3: 커널 퓨전이 아끼는 바이트",
            "5절 + 연습 4: GPU 시간을 올바르게 재는 법",
            "면접 질문 + 프로파일러 이름과 용도 암기 (nsys, ncu, torch.profiler)",
        ]) + r"""
### 왜 이걸 하나

b10에서 3090 Ti의 디코드가 바이트 하한의 3배였습니다. "런타임 오버헤드"라고 이름을 붙였지만, 그게 **구체적으로 뭔지**
설명할 수 있어야 2년차입니다. 그리고 vLLM이 왜 CUDA 그래프를 쓰는지, `torch.compile`이 왜 빨라지는지가 같은 이야기입니다.

---

## 1. CUDA 실행 모델

- **커널**: GPU에서 실행되는 함수. CPU가 "이 커널을 이 크기로 실행하라"고 GPU에 명령(launch)합니다.
- **그리드 → 블록 → 스레드**: 커널 하나는 블록 여러 개로, 블록은 스레드 여러 개(최대 1024)로 구성.
  블록은 SM 하나에 배정되고, 블록 안의 스레드는 공유 메모리를 함께 씁니다.
- **워프**: 하드웨어는 32스레드씩 묶어 같은 명령을 실행(SIMT). 조건문으로 갈라지면 양쪽을 순서대로 → 느려짐.
- **점유율(occupancy)**: SM에 동시에 올라간 워프 수. 많을수록 메모리 대기를 다른 워프로 숨기기 쉽습니다(b02의 latency hiding).
  레지스터나 공유 메모리를 많이 쓰는 커널은 점유율이 떨어집니다.
- **비동기**: CPU는 커널을 GPU의 **스트림**(명령 큐)에 넣고 바로 다음 줄로 갑니다. GPU 작업이 끝났는지는 동기화해야 압니다.

## 2. 메모리 병합 (coalescing)

워프의 32스레드가 메모리를 읽을 때, 하드웨어는 주소들을 **128바이트 세그먼트** 단위로 묶어 가져옵니다.
연속된 주소면 세그먼트 1개, 띄엄띄엄이면 최대 32개. **같은 양의 유효 데이터인데 비용이 32배**가 됩니다.
행렬을 열 방향으로 읽거나, 구조체 배열(AoS)을 쓰면 이런 일이 생깁니다.

### 연습 1 — `my_segments(addresses, seg=128)`: 바이트 주소 리스트가 건드리는 서로 다른 세그먼트 수
"""),
        setup(BOOTSTRAP),
        setup(r"""
import numpy as np
print("준비 완료")
"""),
        exercise(r'''
def my_segments(addresses, seg=128):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
contiguous = [4 * i for i in range(32)]          # float32 32개 연속 = 128바이트
strided = [4 * 32 * i for i in range(32)]        # 32원소 간격 (열 방향 읽기)
assert my_segments(contiguous) == 1
assert my_segments(strided) == 32
assert my_segments([4 * i + 64 for i in range(32)]) == 2, "정렬이 어긋나면 2개"
print("연습 1 통과 — 같은 128바이트를 읽는데 1번 vs 32번")
'''),
        md(r"""
## 3. 커널 실행 오버헤드와 CPU 바운드

커널 하나를 띄우는 데 CPU 쪽 비용이 있습니다: CUDA 드라이버 호출 수 µs, 그리고 **PyTorch eager 모드에서는 파이썬
인터프리터 + 연산자 디스패치 비용이 연산 하나에 수십 µs**. HuggingFace 모델의 디코드 한 스텝은 레이어(28개) × 레이어당
연산 수십 개 = **수백~천 개의 작은 커널**입니다.

CPU와 GPU는 비동기로 겹쳐 돌기 때문에, 한 스텝의 시간은 대략

```
스텝 시간 ≈ max( CPU가 커널을 다 띄우는 시간,  GPU가 커널을 다 실행하는 시간 )
```

- **3090 Ti**: GPU 시간(가중치 읽기) ≈ 16 ms로 짧음 → CPU가 커널을 띄우는 속도를 못 따라감 → **CPU 바운드** → 49 ms
- **Orin**: GPU 시간 ≈ 95~100 ms로 김 → CPU가 충분히 앞서감 → **GPU(대역폭) 바운드** → 93 ms

**같은 코드, 같은 모델인데 장비의 균형에 따라 병목이 뒤집힌 것**이 b10 결과의 메커니즘입니다.

**해결책**
- **CUDA 그래프**: 한 스텝의 커널 수백 개를 한 번 녹화해 두고, 이후에는 **한 번의 launch로 통째로 재생**. CPU 비용이 거의 사라짐.
  vLLM·TensorRT-LLM이 디코드에 기본으로 씁니다(vLLM의 `--enforce-eager`는 이걸 끄는 옵션 — 이 프로젝트의 vLLM 측정이
  eager였던 이유와 그 한계, D-13).
- **커널 퓨전 / `torch.compile`**: 작은 커널 여러 개를 하나로 합쳐 launch 수와 메모리 왕복을 줄임.
- **배치 키우기**: 같은 launch 수로 더 많은 토큰을 처리.

### 연습 2
- `my_step_ms(n_kernels, cpu_us_per_kernel, gpu_ms)`: 위의 max 모델
- `my_cpu_bound(n_kernels, cpu_us_per_kernel, gpu_ms)`: CPU 시간이 GPU 시간보다 길면 True
"""),
        exercise(r'''
def my_step_ms(n_kernels, cpu_us_per_kernel, gpu_ms):
    # TODO
    raise NotImplementedError


def my_cpu_bound(n_kernels, cpu_us_per_kernel, gpu_ms):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
# 가정: 디코드 한 스텝에 커널 ~600개, eager CPU 비용 ~80 µs/커널 (설명용 추정치)
n, cpu_us = 600, 80
t_3090 = my_step_ms(n, cpu_us, gpu_ms=16.4)
t_orin = my_step_ms(n, cpu_us, gpu_ms=99.6)
assert my_cpu_bound(n, cpu_us, 16.4) and not my_cpu_bound(n, cpu_us, 99.6)
assert t_3090 == 48.0 and t_orin == 99.6
graph = my_step_ms(1, 10, gpu_ms=16.4)
assert graph == 16.4, "CUDA 그래프: launch 1번이면 GPU 바운드로 돌아온다"
print(f"연습 2 통과 — eager: 3090 Ti {t_3090:.0f} ms(CPU 바운드), Orin {t_orin:.0f} ms(GPU 바운드); "
      f"CUDA 그래프면 3090 Ti {graph} ms")
'''),
        md(r"""
> 위의 커널 수와 µs는 **설명용 추정치**입니다(실측 아님). 실제 값을 알려면 프로파일러로 커널 개수와 CPU 시간을 재야 합니다.
> 면접에서도 "추정"과 "실측"을 구분해서 말하세요. 이 프로젝트가 실측한 것은 49.46 ms와 16.37 ms 하한뿐입니다.

## 4. 커널 퓨전이 아끼는 것

`y = relu(x * a + b)`를 eager로 하면 커널 3개: 곱셈(읽기 x, 쓰기 t1), 덧셈(읽기 t1, 쓰기 t2), relu(읽기 t2, 쓰기 y).
퓨전하면 커널 1개: 읽기 x, 쓰기 y. 원소별 연산은 강도가 극히 낮아 **메모리 왕복이 곧 시간**입니다.
FlashAttention도 같은 원리를 어텐션 전체에 적용한 것입니다(b07).

### 연습 3 — `my_elementwise_bytes(n, n_ops, dtype_bytes, fused)`
연산마다 n개 읽고 n개 씀(퓨전 안 하면 연산 수만큼 반복, 하면 한 번).
"""),
        exercise(r'''
def my_elementwise_bytes(n, n_ops, dtype_bytes, fused):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
n = 4096 * 4096
assert my_elementwise_bytes(n, 3, 2, fused=False) == 3 * 2 * n * 2
assert my_elementwise_bytes(n, 3, 2, fused=True) == 2 * n * 2
print("연습 3 통과 — 원소별 연산 3개를 합치면 메모리 이동 1/3")
'''),
        md(r"""
## 5. GPU 시간을 올바르게 재기

GPU는 비동기라서 `t0 = time.time(); y = model(x); t1 = time.time()` 은 **커널을 큐에 넣는 시간**만 잽니다.

올바른 방법:
1. **워밍업**: 첫 몇 번은 메모리 할당, 커널 선택(autotune), 캐시 때문에 느립니다. 버립니다.
2. **동기화**: `torch.cuda.synchronize()` 후에 시간을 찍거나, `torch.cuda.Event(enable_timing=True)`로 GPU 쪽에서 잽니다.
3. **반복과 대표값**: 여러 번 재서 **중앙값**. 평균은 튀는 값에 흔들립니다.
4. **환경 고정**: 클럭(DVFS), 온도, 다른 프로세스, 전원 모드. 이 프로젝트는 Orin에서 `jetson_clocks`로 클럭을 고정했고,
   대역폭을 "20 워밍업 / 100 반복 / 3라운드 중앙값"으로 쟀습니다(D-14).

### 연습 4 — `my_robust_ms(samples, warmup)`: 앞의 warmup개를 버리고 중앙값
"""),
        exercise(r'''
def my_robust_ms(samples, warmup):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
s = [250.0, 40.0, 12.1, 12.0, 11.9, 12.2, 30.0, 12.0]
assert abs(my_robust_ms(s, warmup=2) - 12.05) < 1e-9
assert my_robust_ms(s, warmup=0) > 12.05, "워밍업을 안 버리면 왜곡된다"
print("연습 4 통과")
'''),
        md(r"""
## 현업 메모 — 도구 이름과 용도

| 도구 | 무엇을 보나 |
|---|---|
| `torch.profiler` | 파이썬 연산자별 CPU/GPU 시간, 커널 목록. 첫 번째로 켜는 도구 |
| **Nsight Systems (nsys)** | 타임라인: CPU 스레드, 커널 launch, GPU 실행, 메모리 복사가 시간축에 나란히. "GPU가 놀고 있나?"를 봄 |
| **Nsight Compute (ncu)** | 커널 하나의 내부: 달성 대역폭, 점유율, 병합 여부, roofline 위치 |
| `nvidia-smi dmon`, `tegrastats` | 전력·클럭·메모리 사용량 실시간 |
| Triton | 파이썬 문법으로 GPU 커널 작성 (퓨전 커널을 빠르게 만들 때). `torch.compile`의 백엔드 |

nsys 타임라인에서 커널들 **사이에 빈틈**이 많으면 CPU 바운드(launch 오버헤드), 커널이 빽빽하면 GPU 바운드입니다.
3090 Ti 디코드를 nsys로 찍으면 빈틈이 많을 것이라는 게 이 프로젝트의 예측입니다(아직 찍지 않았습니다 — 면접에서 "다음에 할 일"로 말하기 좋음).

## 면접에서 이걸 어떻게 쓰나

**Q. GPU 코드의 시간을 잴 때 주의할 점은?**
> GPU는 비동기로 실행되니 동기화하거나 CUDA 이벤트로 재야 하고, 워밍업을 버리고 여러 번 반복해 중앙값을 씁니다.
> 클럭과 전원 상태 같은 환경도 고정합니다. 저는 Jetson에서 jetson_clocks로 클럭을 고정하지 않았을 때 대역폭 측정이
> 흔들리는 것을 보고 측정 프로토콜을 고정했습니다.

**Q. CUDA 그래프는 왜 쓰나요?**
> 디코드처럼 작은 커널이 수백 개 이어지는 작업은 CPU가 커널을 띄우는 비용이 GPU 실행 시간보다 길어질 수 있습니다.
> CUDA 그래프는 커널 시퀀스를 한 번 녹화해 한 번의 launch로 재생해서 그 CPU 비용을 없앱니다.
"""),
        md("### 답안"),
        solution(r'''
def my_segments(addresses, seg=128):
    return len({a // seg for a in addresses})


def my_step_ms(n_kernels, cpu_us_per_kernel, gpu_ms):
    return max(n_kernels * cpu_us_per_kernel / 1e3, gpu_ms)


def my_cpu_bound(n_kernels, cpu_us_per_kernel, gpu_ms):
    return n_kernels * cpu_us_per_kernel / 1e3 > gpu_ms


def my_elementwise_bytes(n, n_ops, dtype_bytes, fused):
    passes = 1 if fused else n_ops
    return passes * 2 * n * dtype_bytes


def my_robust_ms(samples, warmup):
    return float(np.median(samples[warmup:]))
'''),
    ]
    return write("b11_gpu_programming_profiling.ipynb", "GPU 프로그래밍과 프로파일링", cells)


# ---------------------------------------------------------------------------
def b12():
    cells = [
        md(r"""
# b12. 서빙 시스템 — 배칭, 스케줄링, prefix 캐싱, SLO
""" + HEADER + day_plan(11, "약 3시간 (b11과 같은 날)", [
            "1절: 요청의 일생 — 도착부터 마지막 토큰까지",
            "2절 + 연습 1: 정적 배칭 vs 연속 배칭 시뮬레이션",
            "3절: chunked prefill, P/D 분리, speculative decoding, prefix caching",
            "4절 + 연습 2·3: 백분위수, 리틀의 법칙, goodput",
            "연습 4: LRU 캐시 히트 세기",
            "심화: notebooks/06_serving_metrics_slo.ipynb, 면접 질문",
        ]) + r"""
### 왜 이걸 하나

"LLM 서빙 엔진은 무엇을 하나요?"는 인프라 직무의 대표 질문입니다. vLLM, SGLang, TensorRT-LLM이 하는 일을 한 장의 그림으로
그릴 수 있어야 하고, 이 프로젝트가 그 그림의 **어느 부분**(KV 캐시 용량과 계층)을 다뤘는지 말할 수 있어야 합니다.

---

## 1. 요청의 일생

```
도착 → 대기열 → [스케줄러: KV 블록이 있나? 배치에 넣을까?]
     → prefix 캐시 조회 (같은 앞부분의 KV가 있으면 재사용)
     → prefill (캐시 미스 부분만)  ── 첫 토큰 ──▶ TTFT
     → decode 반복 (매 스텝 다른 요청들과 함께 배치) ── 토큰마다 ──▶ TPOT
     → 종료 (EOS 또는 최대 길이) → KV 블록 반납 (또는 캐시에 남김)
```

## 2. 배칭 — 처리량의 핵심

- **정적 배칭**: B개를 묶어 시작하고, **가장 긴 요청이 끝날 때까지** 다 같이 기다림. 짧은 요청이 끝난 자리는 빈 채로 돎.
- **연속 배칭(continuous / iteration-level batching)**: 매 디코드 스텝마다 끝난 요청을 빼고 대기 중인 요청을 넣음.
  Orca(OSDI'22)가 제안, 현재 모든 엔진의 기본. 처리량이 수 배 오릅니다.

### 연습 1 — 스텝 수 세기
- `my_static_steps(out_lens, B)`: 순서대로 B개씩 묶어, 묶음마다 최대 길이만큼 스텝
- `my_continuous_steps(out_lens, B)`: 슬롯 B개. 매 스텝 활성 요청이 모두 토큰 1개 생성, 다 끝난 요청의 슬롯은
  **다음 스텝부터** 대기열의 다음 요청이 차지. 전부 끝날 때까지의 스텝 수.
"""),
        setup(BOOTSTRAP),
        setup(r"""
import numpy as np
from collections import OrderedDict
print("준비 완료")
"""),
        exercise(r'''
def my_static_steps(out_lens, B):
    # TODO
    raise NotImplementedError


def my_continuous_steps(out_lens, B):
    # TODO: 대기열, 활성 슬롯의 남은 길이 리스트로 시뮬레이션
    raise NotImplementedError
'''),
        test(r'''
assert my_static_steps([10, 1, 1, 1], 2) == 11
assert my_continuous_steps([10, 1, 1, 1], 2) == 10
rng = np.random.default_rng(0)
lens = list(rng.integers(1, 500, size=64))
s, c = my_static_steps(lens, 8), my_continuous_steps(lens, 8)
assert c < s and c >= sum(lens) / 8
print(f"연습 1 통과 — 출력 길이가 제각각인 64개: 정적 {s} 스텝, 연속 {c} 스텝 ({s / c:.2f}배)")
'''),
        md(r"""
## 3. 현대 서빙 엔진의 기법들

| 기법 | 문제 | 해결 |
|---|---|---|
| **PagedAttention** (vLLM) | KV 메모리 낭비 | 블록 단위 할당 (b09) |
| **Prefix caching** (vLLM APC, SGLang RadixAttention) | 같은 앞부분을 매번 prefill | 블록 해시로 KV 재사용. SGLang은 기수 트리(radix tree)로 관리 |
| **Chunked prefill** (Sarathi-Serve) | 긴 prefill이 decode를 막아 TPOT이 튐 | prefill을 조각내 decode 배치에 섞음 |
| **P/D 분리** (DistServe, Splitwise, Mooncake) | prefill(연산)과 decode(메모리)가 서로 방해 | 다른 GPU에서 실행, **KV를 네트워크로 전송** |
| **KV 계층/오프로딩** (LMCache, Mooncake Store, vLLM offload) | GPU에 다 못 담음 | CPU DRAM, SSD, 원격 메모리에 내렸다가 복원 — **이 프로젝트의 주제** |
| **Speculative decoding** | 디코드가 메모리 바운드라 연산기가 놂 | 작은 모델이 추측, 큰 모델이 한 번에 검증 |
| **양자화** (AWQ, GPTQ, FP8) | 가중치·KV가 큼 | 비트 수를 줄임 (b14) |
| **CUDA 그래프** | launch 오버헤드 | b11 |

Mooncake(FAST'25, Moonshot AI의 Kimi 서빙)는 "KV 캐시 중심 아키텍처"를 내세우고 **실제 서비스 trace**를 공개했습니다.
이 프로젝트가 쓴 trace가 그것이고, 512토큰 블록 해시(`hash_ids`)로 재사용 구조가 보존돼 있어 캐시 분석이 가능합니다.

## 4. 지표 — 평균이 아니라 분포

- **백분위수**: p50(중앙값), p90, p99. 서비스 품질은 꼬리(p99)가 결정합니다. "사용자 100명 중 1명은 매번 느리다".
- **SLO**: 예) TTFT p90 ≤ 2초, TPOT ≤ 100 ms.
- **Goodput**: SLO를 **모두** 만족한 요청만 센 처리량(DistServe). 처리량이 높아도 SLO를 어기면 의미가 없습니다.
- **리틀의 법칙**: 시스템 안의 평균 요청 수 L = 도착률 λ × 평균 체류 시간 W. 초당 10요청, 평균 5초 → 동시 50요청 →
  50명분의 KV가 필요. **지연이 늘면 동시 요청이 늘고, KV가 더 필요해지고, 더 느려지는** 악순환이 여기서 나옵니다.

이 프로젝트의 실측(포트폴리오 5면)에서 배운 것: **평균과 중앙값은 다른 이야기를 합니다.** 캐시 히트가 일부 요청에 몰리면
평균 TTFT는 33% 줄어도 중앙값은 그대로일 수 있습니다. 그래서 둘 다, 그리고 히트/미스를 나눠서 보고했습니다.

### 연습 2·3
- `my_percentile(xs, q)`: 선형 보간 백분위수 (넘파이 기본값과 같게). 정렬 후 위치 `(n-1)·q/100`.
- `my_little_L(arrival_per_s, mean_latency_s)`
- `my_goodput(ttfts, tpots, ttft_slo, tpot_slo)`: 둘 다 만족한 비율
"""),
        exercise(r'''
def my_percentile(xs, q):
    # TODO
    raise NotImplementedError


def my_little_L(arrival_per_s, mean_latency_s):
    # TODO
    raise NotImplementedError


def my_goodput(ttfts, tpots, ttft_slo, tpot_slo):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
rng = np.random.default_rng(1)
xs = list(rng.lognormal(7, 0.8, size=101))
for q in (0, 50, 90, 99, 100):
    assert abs(my_percentile(xs, q) - np.percentile(xs, q)) < 1e-9
assert my_little_L(10, 5) == 50
assert my_goodput([100, 900, 3000, 500], [20, 200, 20, 20], 2000, 100) == 0.5
print("연습 2·3 통과")
'''),
        md(r"""
### 연습 4 — LRU 캐시 히트 세기

`my_lru_hits(seq, capacity)`: 키 시퀀스를 차례로 접근. 있으면 히트(가장 최근으로 이동), 없으면 미스 후 삽입,
넘치면 가장 오래된 것 축출. 히트 수를 반환. `OrderedDict`의 `move_to_end`, `popitem(last=False)`를 쓰세요.

이게 이 프로젝트 시뮬레이터(`kvtier/sim.py`)의 바닥에 있는 연산입니다. 거기에 "블록 단위", "접두사 연속",
"2계층", "재사용 가치 정책"을 얹은 것이 b13의 주제입니다.
"""),
        exercise(r'''
def my_lru_hits(seq, capacity):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
seq = list("ABCABDAB")
assert my_lru_hits(seq, 3) == 4    # A B C | A(h) B(h) D(miss, C 축출) A(h) B(h)
assert my_lru_hits(seq, 2) == 0
assert my_lru_hits(seq, 100) == len(seq) - len(set(seq)), "무한 캐시면 처음 본 것 빼고 전부 히트"
print("연습 4 통과 — 용량 2에서는 히트 0. 용량이 모자라면 캐시는 아예 작동하지 않습니다(포트폴리오 5면).")
'''),
        md(r"""
## 현업 메모

- vLLM 주요 옵션: `--max-num-seqs`(동시 배치 상한), `--max-num-batched-tokens`(스텝당 토큰 상한, chunked prefill과 연동),
  `--enable-prefix-caching`, `--kv-cache-dtype fp8`, `--tensor-parallel-size`. `/metrics` 엔드포인트로 Prometheus 지표를 냅니다 —
  이 프로젝트는 prefix 히트율을 그 카운터의 **구간 증분**으로 계산했습니다(누적값을 그대로 쓰면 이전 실행이 섞임).
- 부하 테스트는 **개방 루프**(정해진 도착 시각대로 보냄, 실제 서비스와 비슷)와 **폐쇄 루프**(응답이 오면 다음을 보냄)가 다릅니다.
  폐쇄 루프는 시스템이 느려지면 부하도 줄어서 꼬리 지연을 과소평가합니다. 이 프로젝트의 replayer는 trace의 도착 시각을 재생합니다.
- 라우팅: 여러 서버가 있으면 **같은 prefix를 가진 요청을 같은 서버로** 보내야 캐시가 삽니다(cache-aware routing).

## 면접에서 이걸 어떻게 쓰나

**Q. 연속 배칭이 정적 배칭보다 나은 이유는?**
> 정적 배칭은 배치에서 가장 긴 요청이 끝날 때까지 끝난 요청의 자리가 비어 있습니다. 연속 배칭은 매 디코드 스텝마다 끝난 요청을
> 빼고 새 요청을 넣어 GPU를 계속 채우므로 처리량이 크게 오르고 대기 시간도 줄어듭니다.

**Q. 평균 지연 대신 p99를 보는 이유는?**
> 사용자 경험과 SLO는 꼬리가 결정하기 때문입니다. 또 분포가 치우쳐 있으면 평균과 중앙값이 서로 다른 이야기를 합니다. 제 실험에서
> prefix 캐시는 평균 TTFT를 33% 줄였지만 중앙값은 그대로였는데, 재사용이 일부 요청에 몰려 있었기 때문입니다.
"""),
        md("### 답안"),
        solution(r'''
def my_static_steps(out_lens, B):
    return sum(max(out_lens[i:i + B]) for i in range(0, len(out_lens), B))


def my_continuous_steps(out_lens, B):
    queue = list(out_lens)
    active = []
    steps = 0
    while queue or active:
        while queue and len(active) < B:
            active.append(queue.pop(0))
        steps += 1
        active = [r - 1 for r in active if r - 1 > 0]
    return steps


def my_percentile(xs, q):
    s = sorted(xs)
    pos = (len(s) - 1) * q / 100
    lo = int(np.floor(pos)); hi = int(np.ceil(pos))
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def my_little_L(arrival_per_s, mean_latency_s):
    return arrival_per_s * mean_latency_s


def my_goodput(ttfts, tpots, ttft_slo, tpot_slo):
    ok = sum(1 for a, b in zip(ttfts, tpots) if a <= ttft_slo and b <= tpot_slo)
    return ok / len(ttfts)


def my_lru_hits(seq, capacity):
    cache = OrderedDict(); hits = 0
    for k in seq:
        if k in cache:
            hits += 1; cache.move_to_end(k)
        else:
            if capacity <= 0:
                continue
            cache[k] = True
            if len(cache) > capacity:
                cache.popitem(last=False)
    return hits
'''),
    ]
    return write("b12_serving_systems.ipynb", "서빙 시스템", cells)
