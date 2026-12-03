"""Basics b01-b04: 숫자와 메모리 / 하드웨어 / 선형대수 / 머신러닝 기초.

비전공자용 14일 과정의 앞부분. 각 노트북은 하루(8시간) 분량이다.
"""

from __future__ import annotations

from nbkit import BOOTSTRAP, HEADER, exercise, md, setup, solution, test, write


def day_plan(day: int, read_h: str, items: list[str]) -> str:
    rows = "\n".join(f"| {i + 1} | {t} |" for i, t in enumerate(items))
    return f"""
### Day {day} 시간표 (8시간 이상)

| 블록 | 할 일 |
|---|---|
{rows}

> 읽기 {read_h}. 나머지는 손으로 푸는 시간입니다. **설명을 읽고 이해했다고 느끼는 것과,
> 빈 종이에 다시 쓸 수 있는 것은 다릅니다.** 면접은 후자만 봅니다.
"""


# ---------------------------------------------------------------------------
def b01():
    cells = [
        md(r"""
# b01. 컴퓨터는 숫자를 어떻게 저장하나 — 비트, 바이트, 정밀도
""" + HEADER + day_plan(1, "약 3시간", [
            "본문 1~4절 읽기 (비트/바이트, 단위, 정수, 부동소수점)",
            "연습 1·2 (단위 변환, 모델 크기)",
            "본문 5절 + 연습 3 (bf16 반올림을 비트로 직접 구현)",
            "연습 4 (형식별 최댓값) + '현업 메모' 읽기",
            "맨 아래 면접 질문을 소리 내어 답하기 → 녹음해서 다시 듣기",
            "복습: 오늘 나온 숫자 10개를 빈 종이에 적어 보기",
        ]) + r"""
### 왜 여기서 시작하나

이 프로젝트의 결론은 한 문장입니다. **"LLM 추론의 병목은 계산이 아니라 메모리다."**
메모리 얘기를 하려면 "숫자 하나가 몇 바이트인가"를 먼저 알아야 합니다. 면접관이 "7B 모델은 GPU 메모리를
얼마나 쓰나요?"라고 물으면, 2년차 엔지니어는 3초 안에 "bf16이면 약 14~15 GB"라고 답합니다.
이 노트북이 끝나면 여러분도 그렇게 답하고, **왜** 그런지 설명할 수 있게 됩니다.

---

## 1. 비트와 바이트

- **비트(bit)**: 0 또는 1. 전기가 흐르냐 안 흐르냐. 정보의 최소 단위.
- **바이트(byte)**: 비트 8개. 2⁸ = 256가지 상태를 표현. 메모리 주소는 바이트 단위로 매겨집니다.

비트 n개로 표현할 수 있는 경우의 수는 **2ⁿ**입니다. 이 한 줄이 오늘의 절반입니다.

| 비트 수 | 경우의 수 | 쓰임 |
|---|---|---|
| 4 | 16 | INT4 양자화된 가중치 |
| 8 | 256 | INT8, FP8, 문자 하나(ASCII) |
| 16 | 65,536 | FP16, BF16 — **LLM 추론의 기본 형식** |
| 32 | 약 43억 | FP32 — 학습의 "마스터" 가중치 |

**16진수(hex)**: 비트 4개를 숫자 하나(0~9, A~F)로 적는 표기법. `0xFF` = 1111 1111 = 255.
비트를 다룰 때 사람이 읽기 편하라고 씁니다. 연습 3에서 `0xFFFF0000` 같은 값이 나옵니다.

## 2. 단위 — 면접에서 가장 많이 틀리는 곳

| 이름 | 값 | 어디서 쓰나 |
|---|---|---|
| KB, MB, GB, TB | 10³, 10⁶, 10⁹, 10¹² 바이트 | **대역폭**(GB/s), 디스크 용량, 스펙 시트 |
| KiB, MiB, GiB, TiB | 2¹⁰, 2²⁰, 2³⁰, 2⁴⁰ 바이트 | **메모리 용량**(RAM, GPU 메모리) |

1 GiB = 1,073,741,824 바이트로 1 GB보다 **7.4% 큽니다.** 계산이 몇 %씩 어긋날 때 원인의 대부분이 이것입니다.

- "RTX 3090 Ti는 24 GB" → 실제로는 24 **GiB**(메모리 칩은 2의 거듭제곱 단위로 만듭니다).
- "대역폭 1,008 GB/s" → 10⁹ 단위.
- 이 저장소의 `kvcalc.py`는 `GiB = 1024**3`을 상수로 두고, 대역폭은 10⁹ 단위로 씁니다.

**네트워크·통신은 비트 단위**입니다. "PCIe 4.0 x16 = 32 GB/s"는 바이트지만, "100 Gbps 이더넷"은
비트라서 바이트로는 12.5 GB/s입니다. 8로 나누는 걸 잊지 마세요.

## 3. 정수

8비트로 0~255(unsigned) 또는 -128~127(signed, 2의 보수)을 표현합니다. 양자화(b14)에서
"INT8 가중치"는 이 -128~127 범위의 정수에 **스케일** 하나를 곱해 실수를 근사하는 방법입니다.

## 4. 부동소수점 — 범위와 정밀도의 거래

실수는 과학적 표기법처럼 저장합니다: **(부호) × 1.가수 × 2^(지수)**.

```
FP32 : 부호 1 | 지수 8 | 가수 23     범위 ~1e±38, 유효숫자 약 7자리
FP16 : 부호 1 | 지수 5 | 가수 10     범위 ~6.5e4,  유효숫자 약 3자리
BF16 : 부호 1 | 지수 8 | 가수 7      범위 ~1e±38, 유효숫자 약 2~3자리
FP8 E4M3 : 1 | 4 | 3                 범위 ±448 (추론 가중치·활성값)
FP8 E5M2 : 1 | 5 | 2                 범위 ±57,344 (학습의 그래디언트)
```

- **지수 비트 수 = 범위**(얼마나 크거나 작은 수까지), **가수 비트 수 = 정밀도**(얼마나 촘촘하게).
- **BF16은 "FP32의 위쪽 16비트를 잘라낸 것"** 입니다. 지수가 FP32와 같은 8비트라서 범위가 같고,
  그래서 학습 중 값이 폭발해도 넘치지(overflow) 않습니다. FP16은 65,504를 넘으면 무한대가 되어서
  학습 때 "loss scaling"이라는 보정이 필요했습니다. **이것이 LLM이 BF16을 기본으로 쓰는 이유**입니다.
- 가수 7비트면 1.0 근처의 간격이 2⁻⁷ = 0.0078입니다. 1.003은 BF16으로 표현할 수 없고 1.0이 됩니다.
  신경망은 이 정도 오차에 둔감합니다. 그래서 "정밀도를 깎아서 메모리를 아낀다"가 성립합니다.

### 모델 크기 = 파라미터 수 × 숫자 하나의 바이트

| 모델 | 파라미터 | FP32 | BF16 | INT8 | INT4 |
|---|---|---|---|---|---|
| Qwen2.5-7B | 7.62 B | 30.5 GB | **15.2 GB** | 7.6 GB | 3.8 GB |
| Llama-3-70B | 70.6 B | 282 GB | 141 GB | 71 GB | 35 GB |

Qwen2.5-7B의 가중치를 Orin과 3090 Ti에서 **실제로 쟀더니 15,231,233,024 바이트**였습니다.
7,615,616,512 파라미터 × 2바이트와 **정확히 같습니다.** 이 프로젝트의 첫 번째 "예측 = 실측"입니다.
"""),
        setup(BOOTSTRAP),
        setup(r"""
import numpy as np
KiB, MiB, GiB = 1024, 1024**2, 1024**3
DTYPE_BYTES = {"fp32": 4, "fp16": 2, "bf16": 2, "fp8": 1, "int8": 1, "int4": 0.5}
print("준비 완료")
"""),
        md(r"""
### 연습 1 — 단위 변환

`my_to_gib`는 바이트를 GiB로, `my_to_gb`는 GB(10⁹)로 바꿉니다. `my_bits_to_bytes_per_s`는
"Gbps" 같은 비트 단위 속도를 초당 바이트로 바꿉니다.
"""),
        exercise(r'''
def my_to_gib(nbytes):
    # TODO
    raise NotImplementedError


def my_to_gb(nbytes):
    # TODO
    raise NotImplementedError


def my_bits_to_bytes_per_s(gbps):
    """100 Gbps -> 12.5e9 bytes/s"""
    # TODO
    raise NotImplementedError
'''),
        test(r'''
assert abs(my_to_gib(15_231_233_024) - 14.185) < 1e-3
assert abs(my_to_gb(15_231_233_024) - 15.231) < 1e-3
assert my_bits_to_bytes_per_s(100) == 12.5e9
assert abs(my_to_gib(24 * GiB) - 24) < 1e-12
print("연습 1 통과 — 같은 15.2 GB가 GiB로는 14.2입니다. 7% 차이를 기억하세요.")
'''),
        md(r"""
### 연습 2 — 모델이 GPU에 들어가나

`my_model_bytes(params, dtype)`는 가중치 바이트 수를, `my_fits(params, dtype, vram_gib, reserve_frac)`는
가중치가 VRAM의 `(1 - reserve_frac)` 안에 들어가는지 True/False로 돌려줍니다.
(reserve는 활성값·KV 캐시·CUDA 컨텍스트를 위해 남겨두는 몫입니다. 현업에서는 최소 10~20%를 남깁니다.)
"""),
        exercise(r'''
def my_model_bytes(params, dtype):
    # TODO: DTYPE_BYTES 사용
    raise NotImplementedError


def my_fits(params, dtype, vram_gib, reserve_frac=0.2):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
assert my_model_bytes(7_615_616_512, "bf16") == 15_231_233_024, "실측값과 정확히 같아야 합니다"
assert my_model_bytes(8e9, "int4") == 4e9
assert my_fits(7.6e9, "bf16", 24) is True
assert my_fits(70e9, "bf16", 80) is False, "70B bf16은 H100 80GB 한 장에 안 들어갑니다"
assert my_fits(70e9, "int4", 80) is True
print("연습 2 통과")
'''),
        md(r"""
## 5. BF16 반올림을 비트로 직접 해 보기

FP32 → BF16 변환은 "아래 16비트를 버리는 것"이지만, 그냥 버리면(truncation) 항상 0 쪽으로 깎여
오차가 한쪽으로 쌓입니다. 실제 하드웨어는 **최근접 짝수 반올림(round-to-nearest-even)** 을 합니다.

```
FP32 비트:  [ 위 16비트 (BF16이 될 부분) ][ 아래 16비트 (버릴 부분) ]
반올림:      아래 16비트가 0x8000(정확히 절반)보다 크면 올림, 작으면 버림,
             정확히 절반이면 위쪽의 마지막 비트가 짝수(0)가 되도록.
트릭:        b + 0x7FFF + (위쪽 마지막 비트)  를 한 뒤 아래 16비트를 0으로.
```

`np.float32` 배열의 `.view(np.uint32)`는 같은 메모리를 정수로 "다시 읽기"만 합니다(값 변환 없음).
이게 비트를 만지는 표준 방법입니다.

### 연습 3 — `my_bf16_round(x)`
입력 float32 배열을, BF16으로 반올림한 값을 float32로 돌려주세요. (NaN/무한대는 신경 쓰지 않아도 됩니다.)
덧셈 중 넘침을 피하려면 `np.uint64`로 바꿔서 계산하세요.
"""),
        exercise(r'''
def my_bf16_round(x):
    x = np.asarray(x, dtype=np.float32)
    # TODO: x.view(np.uint32) -> uint64 -> 반올림 트릭 -> 아래 16비트 0 -> uint32 -> view(float32)
    raise NotImplementedError
'''),
        test(r'''
one_plus_half_ulp = 1 + 2**-8          # 1.0과 1.0078125의 정확히 가운데
three_halves = 1 + 3 * 2**-8           # 1.0078125와 1.015625의 정확히 가운데
out = my_bf16_round([1.0, one_plus_half_ulp, three_halves, 3.14159265, -2.5])
assert out[0] == 1.0
assert out[1] == 1.0, "정확히 절반이면 짝수(가수 끝 비트 0) 쪽 -> 1.0"
assert out[2] == 1.015625, "정확히 절반이면 짝수 쪽 -> 1.015625"
assert out[3] == 3.140625
assert out[4] == -2.5, "BF16으로 정확히 표현되는 수는 그대로"
rng = np.random.default_rng(0)
x = rng.standard_normal(10000).astype(np.float32)
rel = np.abs(my_bf16_round(x) - x) / np.abs(x)
assert rel.max() <= 2**-8 + 1e-7, "상대 오차는 2^-8(약 0.4%)을 넘지 않는다"
print(f"연습 3 통과 — 평균 상대오차 {rel.mean():.5f}, 최대 {rel.max():.5f}")
'''),
        md(r"""
### 연습 4 — 형식별 최댓값

IEEE 방식 부동소수점(지수 e비트, 가수 m비트)의 **가장 큰 유한값**은

```
(2 - 2^-m) × 2^(bias),   bias = 2^(e-1) - 1
```

입니다. (지수의 모든 비트가 1인 값은 무한대/NaN용으로 예약되어 있어서, 쓸 수 있는 최대 지수가 bias입니다.)
`my_max_float(e, m)`를 만드세요.

> 예외 하나: **FP8 E4M3**는 무한대를 포기하고 그 자리를 숫자로 써서 최댓값이 240이 아니라 **448**입니다.
> 이런 "형식마다 다른 예외"를 아는 것이 현업 지식입니다. 테스트는 IEEE 방식 형식만 봅니다.
"""),
        exercise(r'''
def my_max_float(e_bits, m_bits):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
assert my_max_float(5, 10) == 65504.0, "FP16"
assert abs(my_max_float(8, 23) - float(np.finfo(np.float32).max)) / 3.4e38 < 1e-6, "FP32"
assert abs(my_max_float(8, 7) - 3.3895313892515355e38) < 1e31, "BF16"
assert my_max_float(5, 2) == 57344.0, "FP8 E5M2"
print("연습 4 통과 — FP16은 65,504에서 넘칩니다. BF16은 FP32와 같은 범위입니다.")
'''),
        md(r"""
## 현업 메모 (2년차가 알고 있는 것)

- **혼합 정밀도(mixed precision)**: 학습 시 연산은 BF16, 가중치의 "원본"과 옵티마이저 상태는 FP32로 둡니다.
  그래서 학습 메모리가 파라미터당 약 16바이트가 됩니다(b14에서 계산).
- **TF32**: NVIDIA Ampere 이후 텐서코어가 FP32 행렬곱을 "가수 10비트"로 몰래 깎아 빠르게 계산하는 모드.
  PyTorch에서 `torch.backends.cuda.matmul.allow_tf32`로 켜고 끕니다. 결과가 미세하게 달라지는 원인이 됩니다.
- **누산(accumulation)은 더 높은 정밀도로**: BF16 × BF16 곱셈의 합은 내부적으로 FP32에 쌓습니다.
  안 그러면 4096개를 더하는 동안 작은 값이 사라집니다.
- **GPU 스펙의 "TFLOPS"는 형식마다 다릅니다.** 3090 Ti는 FP16 텐서코어 약 80 TFLOPS(밀집), FP32 약 40.
  "sparse" 숫자는 2:4 희소성을 가정한 2배 값이라 실제로는 거의 안 나옵니다. Orin의 스펙 "85 TFLOPS"도
  sparse이고, 이 프로젝트는 밀집 기준 약 43을 썼고 실측은 21.4였습니다.

## 오늘의 핵심 숫자 (빈 종이에 다시 써 보세요)

1 GiB = 1.074 GB · BF16 = 2 B · FP8 = 1 B · INT4 = 0.5 B · FP16 최대 65,504 ·
BF16 상대오차 ≤ 0.4% · 7.6B × 2 B = 15.2 GB · 70B BF16 = 141 GB

## 면접에서 이걸 어떻게 쓰나

**Q. FP16과 BF16의 차이는?**
> 둘 다 16비트지만 BF16은 지수 8비트로 FP32와 범위가 같고 가수가 7비트로 정밀도가 낮습니다.
> FP16은 범위가 65,504까지라 학습 중 넘칠 수 있어 loss scaling이 필요했습니다. LLM은 범위가 더 중요해서
> BF16을 기본으로 씁니다.

**Q. 7B 모델을 서빙하는 데 GPU 메모리가 얼마나 필요하나요?**
> 가중치만 BF16 기준 약 15 GB입니다. 여기에 KV 캐시가 사용자 수 × 문맥 길이에 비례해서 붙고,
> 활성값과 런타임 여유분이 더해집니다. 그래서 24 GB 카드면 가중치를 올린 뒤 KV에 7~8 GB 정도만 남습니다.
"""),
        md("### 답안"),
        solution(r'''
def my_to_gib(nbytes):
    return nbytes / GiB


def my_to_gb(nbytes):
    return nbytes / 1e9


def my_bits_to_bytes_per_s(gbps):
    return gbps * 1e9 / 8


def my_model_bytes(params, dtype):
    return params * DTYPE_BYTES[dtype]


def my_fits(params, dtype, vram_gib, reserve_frac=0.2):
    return bool(my_model_bytes(params, dtype) <= vram_gib * GiB * (1 - reserve_frac))


def my_bf16_round(x):
    x = np.asarray(x, dtype=np.float32)
    b = x.view(np.uint32).astype(np.uint64)
    lsb = (b >> 16) & 1
    b = (b + 0x7FFF + lsb) & 0xFFFF0000
    return b.astype(np.uint32).view(np.float32)


def my_max_float(e_bits, m_bits):
    bias = 2 ** (e_bits - 1) - 1
    return (2 - 2.0 ** -m_bits) * 2.0 ** bias
'''),
    ]
    return write("b01_numbers_and_memory.ipynb", "숫자와 메모리", cells)


# ---------------------------------------------------------------------------
def b02():
    cells = [
        md(r"""
# b02. 하드웨어 — CPU와 GPU, 메모리 계층, 대역폭과 지연
""" + HEADER + day_plan(2, "약 3시간", [
            "1~3절: CPU vs GPU, GPU 내부 구조, 메모리 계층표 암기",
            "4절 + 연습 1·2: 전송 시간 모델과 '작은 전송은 손해'",
            "5절 + 연습 3: 리틀의 법칙과 '날아다니는 바이트'",
            "6절: 통합 메모리와 이 프로젝트의 두 장비 (Orin vs 3090 Ti)",
            "현업 메모 읽고 nvidia-smi·tegrastats 출력 예시를 해석해 보기",
            "면접 질문 소리 내어 답하기",
        ]) + r"""
### 왜 하드웨어부터인가

LLM을 "빠르게" 돌리는 일의 90%는 **데이터를 어디에 두고 얼마나 빨리 옮기느냐**입니다.
AI 직무 면접에서 "GPU가 왜 빠른가요?"에 "코어가 많아서요"까지만 답하면 신입 수준입니다.
"코어가 많아서 연산은 남아도는데, **메모리에서 데이터를 가져오는 속도가 못 따라가서** 대부분의 추론은
메모리 대역폭에 묶여 있습니다"라고 답하면 2년차 수준입니다. 오늘은 그 문장을 숫자로 말할 수 있게 됩니다.

---

## 1. CPU와 GPU

| | CPU | GPU |
|---|---|---|
| 코어 | 수 개~수십 개, 각자 똑똑함 (분기 예측, 큰 캐시) | 수천 개, 각자 단순함 |
| 잘하는 일 | 순서대로, 조건문이 많은 일 (운영체제, 웹서버) | 같은 계산을 아주 많은 데이터에 동시에 (행렬곱) |
| 비유 | 박사 8명 | 계산기 든 학생 1만 명 |

신경망은 거의 전부가 **행렬곱**입니다. 행렬곱은 수백만 개의 "곱하고 더하기"가 서로 독립이라 학생 1만 명에게
나눠주기 좋습니다. 이것이 GPU가 AI를 지배하는 이유입니다.

## 2. GPU 안을 조금만 들여다보기

- **SM (Streaming Multiprocessor)**: GPU의 "공장 한 동". 3090 Ti는 84개, Jetson AGX Orin은 16개, H100은 132개.
- **워프(warp)**: 32개 스레드가 **같은 명령을 동시에** 실행하는 묶음. 조건문으로 갈라지면 둘 다 순서대로
  실행해서 느려집니다(warp divergence).
- **텐서 코어**: 작은 행렬곱(예: 16×16)을 한 번에 하는 전용 회로. "AI TFLOPS"는 대부분 여기서 나옵니다.
- **커널(kernel)**: GPU에서 도는 함수 하나. PyTorch의 `a @ b` 한 줄이 커널 하나를 띄웁니다.
  커널을 띄우는 데만 CPU 쪽에서 수 마이크로초가 듭니다 — b10, b11에서 이게 왜 중요한지 봅니다.

## 3. 메모리 계층 — 이 표를 외우세요

가까울수록 빠르고 작고 비쌉니다. 숫자는 자릿수(order of magnitude)를 기억하는 게 목적입니다.

| 계층 | 크기 (대략) | 대역폭 (대략) | 지연 (대략) | 예 |
|---|---|---|---|---|
| 레지스터 | SM당 256 KB | — | 1 사이클 | |
| 공유 메모리 / L1 | SM당 100~256 KB | 수십 TB/s (전체) | 수십 ns | FlashAttention이 여기서 일함 |
| L2 캐시 | 수~50 MB | 수~10 TB/s | 100~200 ns | |
| **GPU 메인 메모리** | 16~192 GB | **0.2~8 TB/s** | 수백 ns | HBM3(H100 3.35 TB/s), GDDR6X(3090 Ti 1 TB/s), LPDDR5(Orin 205 GB/s) |
| 호스트 DRAM (PCIe 너머) | 수백 GB~TB | **PCIe 4.0 x16 ≈ 25 GB/s 실효** | 수 µs | CPU 메모리 |
| CXL 메모리 | TB | 수십 GB/s | 수백 ns~µs | 메모리 확장 장치 (SK hynix 등) |
| NVMe SSD | TB | 3~14 GB/s | 수십~100 µs | |
| 네트워크 (다른 서버) | 무한 | 25~400 Gb/s | µs~ms | RDMA, InfiniBand |

**핵심 관찰**: GPU 메모리와 호스트 메모리 사이에 **대역폭이 40배 넘게** 떨어집니다(1,000 vs 25 GB/s).
이 절벽 때문에 "KV 캐시를 GPU 밖에 두면 느려진다"는 직관이 생깁니다. 그런데 이 프로젝트의 결론은
"그래도 **다시 계산하는 것보다는** 훨씬 빠르다"입니다(b13).

### 대역폭과 지연은 다른 것

고속도로로 비유하면 **대역폭 = 차선 수 × 속도**(초당 몇 대가 지나가나), **지연 = 한 대가 도착하는 데 걸리는
시간**입니다. 큰 파일 하나는 대역폭이, 작은 요청 여러 개는 지연이 지배합니다.

## 4. 전송 시간 모델

데이터 `n` 바이트를 옮기는 시간은 거의 항상 이렇게 근사됩니다.

```
t(n) = 고정비용 + n / 대역폭
```

고정비용은 "요청을 준비하고 DMA 엔진을 깨우고 완료를 알리는" 비용입니다. 이 프로젝트는 3090 Ti의
PCIe 링크에서 **고정비용 0.033 ms, 대역폭 11.5 GB/s**를 실측했습니다(이 보드는 PCIe 3.0이었습니다).

**실효 대역폭** = n / t(n). 작은 전송일수록 고정비용이 비중을 차지해서 실효 대역폭이 떨어집니다.
실측: 64 KiB 전송은 링크 최대의 **16%**, 2 MiB는 92%. 그래서 vLLM 같은 엔진이 KV를 옮길 때
블록을 묶어서 큰 덩어리로 보냅니다.
"""),
        setup(BOOTSTRAP),
        setup(r"""
import numpy as np
KiB, MiB, GiB = 1024, 1024**2, 1024**3
LINK_BW = 11.5e9        # 3090 Ti 보드의 실측 PCIe 3.0 x16 (bytes/s)
LINK_FIXED_MS = 0.033   # 실측 고정비용
print("준비 완료")
"""),
        md(r"""
### 연습 1 — 전송 시간과 실효 대역폭
"""),
        exercise(r'''
def my_transfer_ms(nbytes, bw_bytes_per_s, fixed_ms):
    # TODO: 위 공식. 단위는 ms
    raise NotImplementedError


def my_effective_fraction(nbytes, bw_bytes_per_s, fixed_ms):
    """실효 대역폭 / 링크 대역폭 (0~1)"""
    # TODO
    raise NotImplementedError
'''),
        test(r'''
assert abs(my_transfer_ms(11.5e9, LINK_BW, 0) - 1000) < 1e-9
f64k = my_effective_fraction(64 * KiB, LINK_BW, LINK_FIXED_MS)
f2m = my_effective_fraction(2 * MiB, LINK_BW, LINK_FIXED_MS)
assert 0.10 < f64k < 0.20, f"64 KiB는 링크의 10~20%만 써야 하는데 {f64k:.2f}"
assert f2m > 0.80
print(f"연습 1 통과 — 64 KiB: {f64k:.0%}, 2 MiB: {f2m:.0%} (실측 16%, 92%)")
'''),
        md(r"""
### 연습 2 — 링크를 90% 쓰려면 한 번에 얼마나 보내야 하나

실효 비율 `e = (n/bw) / (fixed + n/bw)` 를 n에 대해 풀면 `n = bw × fixed × e / (1 - e)`.
`my_min_bytes_for(e, bw, fixed_ms)` 를 만드세요.
"""),
        exercise(r'''
def my_min_bytes_for(target_fraction, bw_bytes_per_s, fixed_ms):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
n90 = my_min_bytes_for(0.9, LINK_BW, LINK_FIXED_MS)
assert abs(my_effective_fraction(n90, LINK_BW, LINK_FIXED_MS) - 0.9) < 1e-9
assert 2 * MiB < n90 < 8 * MiB
print(f"연습 2 통과 — 90%를 쓰려면 한 번에 {n90 / MiB:.1f} MiB 이상")
'''),
        md(r"""
## 5. 리틀의 법칙과 "날아다니는 바이트"

메모리는 요청하고 데이터가 오기까지 지연이 있습니다. 그 사이에도 대역폭을 꽉 채우려면
**동시에 요청해 둔 데이터(in-flight bytes)** 가 충분해야 합니다.

```
날아다니는 바이트 = 대역폭 × 지연         (리틀의 법칙 L = λ × W 의 메모리 버전)
```

H100: 3.35 TB/s × 약 600 ns ≈ **2 MB**를 항상 요청 중이어야 대역폭을 다 씁니다. 그래서 GPU는
수만 개 스레드를 동시에 띄워 놓고, 한 워프가 메모리를 기다리는 동안 다른 워프를 실행합니다(latency hiding).
**"GPU는 지연을 줄이는 기계가 아니라 지연을 숨기는 기계다"** — 면접에서 쓰기 좋은 문장입니다.

이 법칙은 서빙에도 그대로 쓰입니다(b12): 동시 요청 수 = 도착률 × 평균 체류 시간.

### 연습 3
"""),
        exercise(r'''
def my_bytes_in_flight(bw_bytes_per_s, latency_s):
    # TODO
    raise NotImplementedError


def my_seconds_to_read_all(nbytes, bw_bytes_per_s):
    """메모리 전체를 한 번 훑는 시간 (s)"""
    # TODO
    raise NotImplementedError
'''),
        test(r'''
assert abs(my_bytes_in_flight(3.35e12, 600e-9) - 2.01e6) < 1e4
# Qwen2.5-7B 가중치를 한 번 다 읽는 시간 = 디코드 한 토큰의 하한 (b10)
t_3090 = my_seconds_to_read_all(15_231_233_024, 930.4e9) * 1e3
t_orin = my_seconds_to_read_all(15_231_233_024, 153.0e9) * 1e3
assert abs(t_3090 - 16.37) < 0.05 and abs(t_orin - 99.55) < 0.1
print(f"연습 3 통과 — 가중치 한 번 읽기: 3090 Ti {t_3090:.1f} ms, Orin {t_orin:.1f} ms")
'''),
        md(r"""
## 6. 통합 메모리(unified memory)와 이 프로젝트의 두 장비

| | RTX 3090 Ti (데스크톱) | Jetson AGX Orin 64GB (엣지 SoC) |
|---|---|---|
| GPU 메모리 | GDDR6X 24 GB, GPU 전용 | LPDDR5 64 GB, **CPU와 공유** |
| 메모리 대역폭 (스펙 / 실측) | 1,008 / 930 GB/s | 204.8 / 153 GB/s |
| CPU↔GPU | PCIe 3.0 x16, 실측 11.5 GB/s | 같은 메모리 → 링크가 없음 |
| FP16 연산 (실측) | 80.6 TFLOPS | 21.4 TFLOPS |

통합 메모리에서는 "호스트 메모리로 KV를 내린다"가 의미가 없습니다. 같은 물리 메모리이기 때문입니다.
그래서 이 프로젝트는 Orin에서 2차 계층을 **NVMe SSD**로 바꿨습니다. Apple M 시리즈, NVIDIA GH200
(Grace CPU + Hopper GPU, NVLink-C2C 900 GB/s), AMD MI300A도 이 방향입니다 — "메모리 계층이 바뀌면
KV를 어디에 둘지도 바뀐다"는 것이 이 분야의 현재 진행형 질문입니다.

## 현업 메모

- `nvidia-smi`: 메모리 사용량, 전력, 클럭, 사용률. 단 **"GPU-Util 100%"는 "커널이 하나라도 돌고 있었다"는 뜻**이지
  연산기를 다 쓴다는 뜻이 아닙니다. 진짜 효율은 MFU/MBU(b10)로 봅니다.
- Jetson에는 `nvidia-smi`가 없고 `tegrastats`, `jetson_clocks`를 씁니다. 이 프로젝트는 측정 전에
  `jetson_clocks`로 **클럭을 고정**했습니다. 안 그러면 DVFS(전력에 따라 클럭이 오르내림)가 측정값을 흔듭니다.
- **pinned(page-locked) 메모리**: 운영체제가 다른 곳으로 옮기지 못하게 고정한 호스트 메모리. GPU의 DMA 엔진이
  직접 읽을 수 있어 전송이 빠르고 비동기로 할 수 있습니다. `tensor.pin_memory()`.
- PCIe 세대별 x16 이론치(단방향): 3.0 ≈ 16 GB/s, 4.0 ≈ 32, 5.0 ≈ 64. 실효는 70~85%.
- NVMe를 잴 때는 **운영체제 페이지 캐시**를 조심하세요. 방금 쓴 파일은 RAM에 남아 있어서 "SSD가 20 GB/s"
  같은 거짓 숫자가 나옵니다. 이 프로젝트는 `fsync` + `posix_fadvise(DONTNEED)`로 캐시를 비우고 쟀습니다.

## 면접에서 이걸 어떻게 쓰나

**Q. GPU가 AI에 적합한 이유는?**
> 신경망 연산의 대부분이 서로 독립적인 곱셈-덧셈의 묶음인 행렬곱이라 수천 개 코어에 나눠 줄 수 있고,
> 텐서코어가 이를 전용 회로로 처리합니다. 다만 LLM 추론에서는 연산보다 메모리 대역폭이 먼저 한계에 닿는
> 경우가 많아서, HBM 같은 고대역폭 메모리가 같이 중요합니다.

**Q. 대역폭과 지연의 차이는?**
> 대역폭은 단위 시간당 옮기는 양, 지연은 요청 하나가 도착하는 데 걸리는 시간입니다. 전송 시간은
> 고정비용 + 크기/대역폭으로 근사되고, 작은 전송은 고정비용이 지배해서 실효 대역폭이 떨어집니다.
> 제 측정에서 64 KiB 전송은 PCIe 링크의 16%만 썼습니다.
"""),
        md("### 답안"),
        solution(r'''
def my_transfer_ms(nbytes, bw_bytes_per_s, fixed_ms):
    return fixed_ms + nbytes / bw_bytes_per_s * 1e3


def my_effective_fraction(nbytes, bw_bytes_per_s, fixed_ms):
    ideal = nbytes / bw_bytes_per_s * 1e3
    return ideal / my_transfer_ms(nbytes, bw_bytes_per_s, fixed_ms)


def my_min_bytes_for(target_fraction, bw_bytes_per_s, fixed_ms):
    e = target_fraction
    return bw_bytes_per_s * (fixed_ms / 1e3) * e / (1 - e)


def my_bytes_in_flight(bw_bytes_per_s, latency_s):
    return bw_bytes_per_s * latency_s


def my_seconds_to_read_all(nbytes, bw_bytes_per_s):
    return nbytes / bw_bytes_per_s
'''),
    ]
    return write("b02_hardware_memory_hierarchy.ipynb", "하드웨어와 메모리 계층", cells)


# ---------------------------------------------------------------------------
def b03():
    cells = [
        md(r"""
# b03. 넘파이와 선형대수 — 벡터, 행렬곱, 그리고 FLOPs 세기
""" + HEADER + day_plan(3, "약 3시간", [
            "1~2절: 벡터·내적·행렬의 의미 (그림을 직접 그려 보기)",
            "연습 1: 행렬곱을 for문으로 직접 구현",
            "3절 + 연습 2: FLOPs와 바이트 세기, 산술 강도",
            "4절 + 연습 3: 안정적인 softmax, 브로드캐스팅",
            "부록 셀로 for문 vs 넘파이 속도 직접 재 보기",
            "면접 질문 + 오늘의 공식 5개 암기",
        ]) + r"""
### 왜 이걸 하나

트랜스포머는 "행렬곱 + softmax + 덧셈" 거의 그게 전부입니다. 행렬곱의 **모양(shape)** 을 머릿속에서 굴릴 수
있어야 b07의 어텐션이 읽히고, **FLOPs와 바이트**를 셀 수 있어야 b10의 "왜 디코드는 메모리에 묶이나"가
설명됩니다. 수학을 잘할 필요는 없습니다. 모양을 맞추는 습관만 있으면 됩니다.

---

## 1. 벡터와 내적

벡터는 숫자의 나열입니다. `[0.2, -1.3, 0.7]`. LLM에서 토큰 하나는 길이 3,584짜리 벡터(Qwen2.5-7B의 hidden)로
표현됩니다.

**내적(dot product)**: 같은 길이의 두 벡터를 원소끼리 곱해서 더한 것. `a·b = Σ aᵢbᵢ`.
의미: **두 벡터가 얼마나 같은 방향을 보나.** 어텐션의 "이 토큰이 저 토큰과 얼마나 관련 있나"가 바로 내적입니다.
길이로 나누면 **코사인 유사도**(-1~1)가 되고, 검색·추천·RAG에서 매일 씁니다.

## 2. 행렬과 행렬곱

행렬 `A`(m×k)와 `B`(k×n)를 곱하면 `C`(m×n). **안쪽 차원 k가 같아야 하고, 바깥 차원이 남습니다.**

```
C[i, j] = Σ_t A[i, t] × B[t, j]        (A의 i번째 행과 B의 j번째 열의 내적)
```

신경망의 "선형층(linear layer)"은 입력 `x`(토큰 수 × d_in)에 가중치 `W`(d_in × d_out)를 곱하는 것입니다.
**행렬은 "벡터를 다른 공간으로 옮기는 함수"** 라고 생각하면 됩니다.

배치 차원: 넘파이의 `@`는 앞쪽 차원을 배치로 취급합니다. `(B, m, k) @ (B, k, n) → (B, m, n)`.
어텐션의 "헤드마다 따로 행렬곱"이 이걸로 한 줄이 됩니다.

### 연습 1 — for문 행렬곱
넘파이 없이 for문 세 개로 `my_matmul_loops(A, B)`를 구현하세요. (입력은 넘파이 배열이지만
`A[i, t] * B[t, j]` 같은 원소 접근만 쓰세요.) 모양이 안 맞으면 `ValueError`를 내세요.
"""),
        setup(BOOTSTRAP),
        setup(r"""
import numpy as np
rng = np.random.default_rng(0)
print("준비 완료")
"""),
        exercise(r'''
def my_matmul_loops(A, B):
    # TODO: 모양 확인 -> 결과 0행렬 -> 삼중 for문
    raise NotImplementedError
'''),
        test(r'''
A = rng.standard_normal((3, 4)); B = rng.standard_normal((4, 5))
assert np.allclose(my_matmul_loops(A, B), A @ B)
try:
    my_matmul_loops(A, A)
    raise AssertionError("(3,4)@(3,4)는 ValueError여야 합니다")
except ValueError:
    pass
print("연습 1 통과")
'''),
        md(r"""
## 3. FLOPs와 바이트 — 성능을 말하는 두 개의 단위

**FLOP** = 부동소수점 연산 1회. 행렬곱의 `C[i,j]` 하나에 곱셈 k번 + 덧셈 k번 = 2k FLOPs. 원소가 m×n개이므로

```
행렬곱 FLOPs = 2 × m × k × n
```

**바이트**: 행렬곱은 최소한 A, B를 읽고 C를 써야 합니다.

```
최소 메모리 이동 = (m·k + k·n + m·n) × 원소 바이트
```

**산술 강도(arithmetic intensity)** = FLOPs ÷ 바이트. "바이트 하나 가져올 때마다 계산을 몇 번 하나".
이게 크면 연산기가, 작으면 메모리가 병목입니다(b10의 roofline).

- **GEMM**(행렬 × 행렬, m이 큼): 강도가 수백~수천. 연산기가 병목. → **prefill**(프롬프트 전체를 한 번에)
- **GEMV**(벡터 × 행렬, m=1): 강도가 약 1. 메모리가 병목. → **decode**(토큰 하나씩 생성)

이 두 줄이 이 프로젝트의 물리학 전부입니다. 3090 Ti는 바이트 하나당 약 87 FLOP을 할 수 있는데(80.6 TFLOPS ÷
930 GB/s), GEMV는 1밖에 안 시키니 연산기의 99%가 놀고 있습니다.

### 연습 2
"""),
        exercise(r'''
def my_matmul_flops(m, k, n):
    # TODO
    raise NotImplementedError


def my_matmul_bytes(m, k, n, dtype_bytes=2):
    # TODO
    raise NotImplementedError


def my_intensity(m, k, n, dtype_bytes=2):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
assert my_matmul_flops(2, 3, 4) == 48
assert my_matmul_bytes(1, 4096, 4096, 2) == (4096 + 4096 * 4096 + 4096) * 2
gemv = my_intensity(1, 4096, 4096)
gemm = my_intensity(4096, 4096, 4096)
assert 0.99 < gemv < 1.0, f"GEMV 강도는 1보다 약간 작다: {gemv}"
assert 1300 < gemm < 1400
print(f"연습 2 통과 — GEMV 강도 {gemv:.3f}, GEMM 강도 {gemm:.0f} FLOP/B")
'''),
        md(r"""
## 4. softmax와 브로드캐스팅

**softmax**: 실수 벡터를 "합이 1인 확률"로 바꿉니다. `softmax(x)ᵢ = exp(xᵢ) / Σ exp(xⱼ)`.
LLM의 마지막 출력(다음 토큰 확률)과 어텐션 가중치가 모두 softmax입니다.

**수치 안정성**: `exp(1000)`은 무한대입니다. 그런데 softmax는 모든 x에서 같은 상수를 빼도 결과가 같습니다.
그래서 **최댓값을 먼저 빼고** 계산합니다. 이걸 모르면 학습이 NaN으로 터집니다 — 면접 단골입니다.

**브로드캐스팅**: 모양이 다른 배열끼리 연산할 때 크기 1인 차원을 자동으로 늘려 줍니다.
`X`(N×d)에서 행마다 최댓값 `X.max(axis=-1, keepdims=True)`(N×1)를 빼면 각 행에서 그 행의 최댓값이 빠집니다.
`keepdims=True`가 핵심입니다.

### 연습 3
- `my_softmax(x, axis=-1)`: 안정적인 softmax
- `my_cosine_matrix(X, Y)`: X(N×d), Y(M×d)의 모든 쌍의 코사인 유사도(N×M). for문 없이.
"""),
        exercise(r'''
def my_softmax(x, axis=-1):
    # TODO: max 빼기 -> exp -> 합으로 나누기 (keepdims!)
    raise NotImplementedError


def my_cosine_matrix(X, Y):
    # TODO: 각 행을 길이 1로 정규화한 뒤 행렬곱
    raise NotImplementedError
'''),
        test(r'''
p = my_softmax(np.array([[1000.0, 1001.0, 1002.0], [0.0, 0.0, 0.0]]))
assert np.all(np.isfinite(p)), "큰 값에서 inf/NaN이 나오면 안 됩니다"
assert np.allclose(p.sum(axis=-1), 1)
assert np.allclose(p[1], 1 / 3)
assert np.allclose(p[0], my_softmax(np.array([0.0, 1.0, 2.0])))
X = rng.standard_normal((5, 8)); Y = rng.standard_normal((3, 8))
C = my_cosine_matrix(X, Y)
assert C.shape == (5, 3) and np.all(np.abs(C) <= 1 + 1e-9)
assert np.allclose(my_cosine_matrix(X, 2 * X).diagonal(), 1), "방향이 같으면 1"
print("연습 3 통과")
'''),
        md(r"""
### 부록 — for문과 넘파이의 속도 차이 (채점 없음, 직접 실행해 보세요)
"""),
        md(r"""
```python
import time
A = rng.standard_normal((80, 80)); B = rng.standard_normal((80, 80))
t = time.perf_counter(); my_matmul_loops(A, B); t_loop = time.perf_counter() - t
t = time.perf_counter(); A @ B; t_np = time.perf_counter() - t
print(f"for문 {t_loop*1e3:.1f} ms, numpy {t_np*1e3:.3f} ms, {t_loop/t_np:.0f}배")
```

보통 수백~수천 배 차이가 납니다. 넘파이는 내부에서 C/Fortran으로 쓰인 BLAS 라이브러리(OpenBLAS, MKL)를 부르고,
CPU의 SIMD 명령과 캐시를 최대로 씁니다. **"파이썬 for문을 줄이고 큰 연산 한 번으로 묶어라(vectorize)"** 는
GPU에서도 똑같이 성립합니다 — 파이썬에서 작은 커널을 수천 번 띄우는 것이 3090 Ti 디코드가 하한의 3배 느린
이유였습니다(b10).

## 현업 메모

- PyTorch 텐서는 넘파이 배열과 거의 같은 API입니다. `x.shape`, `x @ w`, `x.softmax(-1)`.
  차이는 `device`(cpu/cuda)와 자동 미분(`requires_grad`).
- `einsum`: `np.einsum("bhqd,bhkd->bhqk", Q, K)` 처럼 인덱스로 연산을 적습니다. 어텐션 코드를 읽을 때 자주 보입니다.
- **메모리 레이아웃**: 같은 모양이라도 행 우선(row-major)/열 우선, 연속(contiguous) 여부에 따라 속도가 다릅니다.
  `x.T`는 복사 없이 "보는 방법"만 바꾸고, 일부 커널은 연속 메모리를 요구해서 `.contiguous()`가 필요합니다.
- `F.linear(x, W)`는 `x @ W.T`입니다. 이 프로젝트의 대역폭 측정(D-14)이 `F.linear(x[1,k], W[n,k])`를 쓰는 이유는
  그것이 디코드가 실제로 메모리를 읽는 모양이기 때문입니다.

## 오늘의 공식 5개
행렬곱 모양 `(m,k)@(k,n)=(m,n)` · FLOPs `2mkn` · 바이트 `(mk+kn+mn)·b` · 강도 = FLOPs/바이트 ·
softmax는 max를 빼고

## 면접에서 이걸 어떻게 쓰나

**Q. 행렬곱의 연산량은?**
> (m×k)(k×n)이면 2mkn FLOPs입니다. 곱셈과 덧셈이 각각 mkn번이라 2가 붙습니다.

**Q. softmax를 구현할 때 주의할 점은?**
> 지수 함수가 넘치지 않도록 입력에서 최댓값을 빼고 계산합니다. 수학적으로 결과는 같습니다.
> 손실 계산까지 할 때는 log-softmax와 cross-entropy를 합쳐서 log-sum-exp 형태로 계산하는 게 더 안정적입니다.
"""),
        md("### 답안"),
        solution(r'''
def my_matmul_loops(A, B):
    m, k = A.shape
    k2, n = B.shape
    if k != k2:
        raise ValueError(f"inner dims differ: {A.shape} @ {B.shape}")
    C = np.zeros((m, n))
    for i in range(m):
        for j in range(n):
            s = 0.0
            for t in range(k):
                s += A[i, t] * B[t, j]
            C[i, j] = s
    return C


def my_matmul_flops(m, k, n):
    return 2 * m * k * n


def my_matmul_bytes(m, k, n, dtype_bytes=2):
    return (m * k + k * n + m * n) * dtype_bytes


def my_intensity(m, k, n, dtype_bytes=2):
    return my_matmul_flops(m, k, n) / my_matmul_bytes(m, k, n, dtype_bytes)


def my_softmax(x, axis=-1):
    x = np.asarray(x, dtype=float)
    z = x - x.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def my_cosine_matrix(X, Y):
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    Yn = Y / np.linalg.norm(Y, axis=1, keepdims=True)
    return Xn @ Yn.T
'''),
    ]
    return write("b03_numpy_linear_algebra.ipynb", "넘파이와 선형대수", cells)


# ---------------------------------------------------------------------------
def b04():
    cells = [
        md(r"""
# b04. 머신러닝 기초 — 데이터, 손실, 경사하강법, 일반화
""" + HEADER + day_plan(4, "약 3시간", [
            "1~2절: '학습'의 정의, 학습 방식 네 가지, 손실 함수",
            "3절 + 연습 1·2: 경사하강법으로 선형회귀를 직접 학습",
            "4절 + 연습 3: 과적합, 정규화, 릿지 회귀 닫힌 해",
            "5절 + 연습 4: 평가 지표 (정밀도·재현율·F1)",
            "현업 메모: 데이터 누수, 불균형, 분포 이동 사례 정리",
            "면접 질문 10개 소리 내어 답하기 (interview/qa_ai_basics.md 1~15번)",
        ]) + r"""
### 왜 이걸 하나

AI 직무 면접의 첫 10분은 거의 항상 기초입니다. "과적합이 뭔가요", "정밀도와 재현율의 차이는", "경사하강법을
설명해 보세요". 여기서 막히면 프로젝트 얘기까지 가지 못합니다. LLM도 결국 이 틀 — **데이터, 모델, 손실, 최적화,
평가** — 위에 있습니다. 규모만 다릅니다.

---

## 1. 학습이란

"입력 x → 출력 y"인 **함수를 데이터로부터 찾는 것**입니다. 함수의 모양(모델)을 정해 두고, 그 안의 숫자
(파라미터)를 데이터에 맞게 조정합니다.

| 학습 방식 | 정답(라벨)이 | 예 |
|---|---|---|
| 지도학습 | 있음 | 스팸 분류, 집값 예측 |
| 비지도학습 | 없음 | 군집화, 차원 축소 |
| **자기지도학습** | 데이터 자체에서 만듦 | **LLM 사전학습**: "다음 토큰"이 정답 |
| 강화학습 | 보상만 있음 | 게임, **RLHF**(사람 선호로 LLM 미세조정) |

LLM이 인터넷 텍스트를 라벨 없이 학습할 수 있는 이유가 자기지도학습입니다. 문장 자체가 정답을 들고 있습니다.

## 2. 손실 함수 — "얼마나 틀렸나"를 숫자 하나로

- **MSE (평균제곱오차)**: 회귀. `mean((ŷ - y)²)`. 큰 오차를 크게 벌줍니다.
- **Cross-Entropy (교차 엔트로피)**: 분류. 정답 클래스에 준 확률 p에 대해 `-log p`. 정답에 확률 1을 주면 0,
  0.01을 주면 4.6. **LLM 학습의 손실이 바로 이것**입니다 — 정답 다음 토큰에 준 확률의 -log.

## 3. 경사하강법 (Gradient Descent)

손실을 파라미터의 함수로 보면 "산"이 됩니다. **기울기(gradient)** 는 가장 가파르게 올라가는 방향입니다.
반대로 조금씩 걸어 내려갑니다.

```
w ← w - 학습률 × ∂손실/∂w
```

- **학습률(learning rate)**: 너무 크면 골짜기를 넘어가 발산, 너무 작으면 영원히 걸림. 가장 중요한 하이퍼파라미터.
- **미니배치 SGD**: 전체 데이터 대신 일부(배치)로 기울기를 추정. 빠르고, 잡음이 오히려 일반화를 돕기도 합니다.
- **에폭(epoch)**: 전체 데이터를 한 바퀴. LLM 사전학습은 보통 1에폭 근처입니다(데이터가 너무 많아서).

선형회귀 `ŷ = Xw + b`, MSE 손실의 기울기는

```
∂L/∂w = (2/N) Xᵀ(ŷ - y)        ∂L/∂b = (2/N) Σ(ŷ - y)
```

### 연습 1·2
"""),
        setup(BOOTSTRAP),
        setup(r"""
import numpy as np
rng = np.random.default_rng(42)
N, D = 200, 3
X_data = rng.standard_normal((N, D))
W_TRUE = np.array([2.0, -1.0, 0.5]); B_TRUE = 0.3
y_data = X_data @ W_TRUE + B_TRUE + 0.05 * rng.standard_normal(N)
print("데이터:", X_data.shape, y_data.shape)
"""),
        exercise(r'''
def my_mse(y_hat, y):
    # TODO
    raise NotImplementedError


def my_mse_grads(X, y, w, b):
    """(dL/dw, dL/db) for y_hat = X @ w + b"""
    # TODO
    raise NotImplementedError


def my_fit_linear(X, y, lr=0.1, steps=500):
    """0에서 시작해서 경사하강법. (w, b, 손실 기록 리스트) 반환"""
    # TODO
    raise NotImplementedError
'''),
        test(r'''
assert my_mse(np.array([1.0, 2.0]), np.array([1.0, 4.0])) == 2.0
# 기울기를 수치 미분과 비교 — 현업에서 직접 짠 역전파를 검증하는 표준 방법(gradient check)
w0 = rng.standard_normal(D); b0 = 0.1; eps = 1e-6
gw, gb = my_mse_grads(X_data, y_data, w0, b0)
for i in range(D):
    wp = w0.copy(); wp[i] += eps; wm = w0.copy(); wm[i] -= eps
    num = (my_mse(X_data @ wp + b0, y_data) - my_mse(X_data @ wm + b0, y_data)) / (2 * eps)
    assert abs(num - gw[i]) < 1e-5, (i, num, gw[i])
w, b, hist = my_fit_linear(X_data, y_data)
assert np.allclose(w, W_TRUE, atol=0.02) and abs(b - B_TRUE) < 0.02
assert hist[-1] < hist[0] / 100, "손실이 충분히 줄어야 합니다"
print(f"연습 1·2 통과 — w={np.round(w, 3)}, b={b:.3f}, 손실 {hist[0]:.3f} -> {hist[-1]:.4f}")
'''),
        md(r"""
## 4. 일반화 — 외우는 것과 배우는 것

모델의 진짜 목표는 **본 적 없는 데이터**에서 잘하는 것입니다.

- **과소적합(underfitting)**: 모델이 너무 단순. 학습 데이터에서도 못함.
- **과적합(overfitting)**: 학습 데이터를 외움. 학습 손실은 낮은데 검증 손실은 높음.
- **데이터 분할**: 학습(train)으로 파라미터를, 검증(validation)으로 하이퍼파라미터를 고르고,
  시험(test)은 **마지막에 한 번만** 봅니다. 시험 데이터를 보고 뭔가를 고치는 순간 그건 검증 데이터가 됩니다.
- **편향-분산 트레이드오프**: 단순한 모델은 편향이 크고, 복잡한 모델은 분산(데이터에 따라 출렁임)이 큽니다.
  (대형 신경망은 "double descent"로 이 직관을 일부 깨지만, 면접 기본 답은 트레이드오프입니다.)

**정규화(regularization)** — 과적합을 줄이는 장치들:
- **L2 (weight decay)**: 손실에 `λ‖w‖²`를 더해 가중치를 작게 유지. 선형회귀에 쓰면 **릿지 회귀**.
- **드롭아웃**: 학습 중 뉴런을 무작위로 끔.
- **조기 종료**: 검증 손실이 오르기 시작하면 멈춤.
- **데이터 증강**, 더 많은 데이터 — 가장 강력한 정규화.

릿지 회귀는 닫힌 해가 있습니다: `w = (XᵀX + λI)⁻¹ Xᵀy` (편향은 생략하고 생각합니다).

### 연습 3 — `my_ridge(X, y, lam)`
`np.linalg.solve`를 쓰세요(역행렬을 직접 구하는 것보다 빠르고 안정적입니다 — 이것도 현업 상식).
"""),
        exercise(r'''
def my_ridge(X, y, lam):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
w0 = my_ridge(X_data, y_data - B_TRUE, 0.0)
w_ls = np.linalg.lstsq(X_data, y_data - B_TRUE, rcond=None)[0]
assert np.allclose(w0, w_ls), "lam=0이면 최소제곱과 같다"
norms = [np.linalg.norm(my_ridge(X_data, y_data, lam)) for lam in (0, 10, 100, 1000)]
assert all(a > b for a, b in zip(norms, norms[1:])), "lam이 커질수록 가중치가 작아진다"
print("연습 3 통과 — λ:", [0, 10, 100, 1000], "‖w‖:", np.round(norms, 3))
'''),
        md(r"""
## 5. 평가 지표

이진 분류의 네 칸: TP(맞게 양성), FP(틀리게 양성), FN(놓친 양성), TN(맞게 음성).

| 지표 | 식 | 질문 |
|---|---|---|
| 정확도 | (TP+TN)/전체 | 전체 중 맞힌 비율 — **불균형 데이터에서 속기 쉬움** |
| 정밀도 (precision) | TP/(TP+FP) | 양성이라고 한 것 중 진짜는? (스팸 필터: 정상 메일을 버리면 안 됨) |
| 재현율 (recall) | TP/(TP+FN) | 진짜 양성 중 찾아낸 것은? (암 진단: 놓치면 안 됨) |
| F1 | 2PR/(P+R) | 둘의 조화평균 |
| AUC-ROC | 임계값 전체에 대한 성능 | 임계값에 무관한 비교 |

사기 거래가 1%인 데이터에서 "전부 정상"이라고 하면 정확도 99%, 재현율 0%입니다.

LLM 평가는 다릅니다: **perplexity**(b06), 벤치마크 정답률(MMLU 등), 사람/LLM 판정, 그리고 서빙에서는
**TTFT·TPOT·처리량·SLO 충족률**(b12) — 이 프로젝트가 다루는 쪽입니다.

### 연습 4 — `my_prf(y_true, y_pred)` → (precision, recall, f1). 분모가 0이면 0.
"""),
        exercise(r'''
def my_prf(y_true, y_pred):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
yt = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
yp = np.array([1, 1, 0, 1, 0, 0, 0, 0, 0, 0])
p, r, f = my_prf(yt, yp)
assert abs(p - 2/3) < 1e-12 and abs(r - 2/3) < 1e-12 and abs(f - 2/3) < 1e-12
assert my_prf(yt, np.zeros(10, dtype=int)) == (0.0, 0.0, 0.0), "전부 음성이면 0"
print("연습 4 통과")
'''),
        md(r"""
## 현업 메모

- **데이터 누수(leakage)**: 미래 정보나 정답이 입력에 섞이는 것. 예: 정규화 통계를 전체 데이터로 계산한 뒤 분할,
  같은 사용자의 데이터가 학습/시험 양쪽에. LLM에서는 **벤치마크 오염**(시험 문제가 학습 데이터에 포함)이 같은 문제입니다.
- **분포 이동(distribution shift)**: 배포 후 입력 분포가 바뀜. 서빙 시스템에서도 같습니다 — 이 프로젝트가 대화형과
  에이전트형 trace를 따로 분석한 이유는 워크로드 분포가 바뀌면 캐시 재사용률이 1.5배 달라지기 때문입니다.
- **재현성**: 시드 고정, 데이터 버전, 코드 커밋, 하드웨어 상태 기록. 이 프로젝트는 `results/env_orin.csv`에 측정 당시
  클럭·전원 모드까지 남겼습니다.
- 옵티마이저 기본값: 현대 딥러닝은 거의 **AdamW**(b05). 학습률 **워밍업 + 코사인 감소** 스케줄이 표준입니다.

## 면접에서 이걸 어떻게 쓰나

**Q. 과적합을 어떻게 알아차리고 어떻게 줄이나요?**
> 학습 손실은 계속 내려가는데 검증 손실이 오르기 시작하면 과적합입니다. 데이터를 늘리거나 증강하고,
> weight decay·드롭아웃·조기 종료를 쓰고, 모델 크기를 줄이는 방법이 있습니다.

**Q. 정밀도와 재현율 중 무엇을 중시하나요?**
> 비용 구조에 달렸습니다. 놓치는 비용이 크면(질병, 사기) 재현율, 잘못 경보하는 비용이 크면(스팸 필터) 정밀도입니다.
> 불균형 데이터에서는 정확도 대신 이 둘이나 PR-AUC를 봅니다.
"""),
        md("### 답안"),
        solution(r'''
def my_mse(y_hat, y):
    return float(np.mean((y_hat - y) ** 2))


def my_mse_grads(X, y, w, b):
    r = X @ w + b - y
    n = len(y)
    return 2 / n * X.T @ r, 2 / n * r.sum()


def my_fit_linear(X, y, lr=0.1, steps=500):
    w = np.zeros(X.shape[1]); b = 0.0; hist = []
    for _ in range(steps):
        hist.append(my_mse(X @ w + b, y))
        gw, gb = my_mse_grads(X, y, w, b)
        w = w - lr * gw
        b = b - lr * gb
    return w, b, hist


def my_ridge(X, y, lam):
    d = X.shape[1]
    return np.linalg.solve(X.T @ X + lam * np.eye(d), X.T @ y)


def my_prf(y_true, y_pred):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f
'''),
    ]
    return write("b04_ml_basics.ipynb", "머신러닝 기초", cells)
