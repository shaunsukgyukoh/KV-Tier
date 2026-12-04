"""Basics b05-b08: 신경망 / 토큰·언어모델 / 어텐션·트랜스포머 / 생성과 KV 캐시."""

from __future__ import annotations

from nb_basics_a import day_plan
from nbkit import BOOTSTRAP, HEADER, exercise, md, setup, solution, test, write


# ---------------------------------------------------------------------------
def b05():
    cells = [
        md(r"""
# b05. 신경망과 역전파 — 손으로 한 번 짜 보면 평생 갑니다
""" + HEADER + day_plan(5, "약 3시간", [
            "1~2절: 뉴런, 활성화 함수, 왜 비선형이 필요한가",
            "3절 + 연습 1: softmax + cross-entropy의 기울기 (p - y)",
            "연습 2: 2층 신경망으로 XOR를 역전파로 직접 학습 (오늘의 핵심, 2시간 잡으세요)",
            "4절 + 연습 3: Adam 한 스텝 직접 구현, 옵티마이저 상태의 메모리",
            "5절 + 연습 4: LayerNorm과 RMSNorm",
            "면접 질문 + '역전파를 칠판에 설명하기' 연습",
        ]) + r"""
### 왜 이걸 하나

PyTorch가 역전파를 자동으로 해 주니 직접 짤 일은 없습니다. 그래도 면접관은 "역전파를 설명해 보세요"를 묻습니다.
**미분의 연쇄 법칙이 계산 그래프를 거꾸로 흐른다**는 것을 한 번 손으로 짜 보면, 그다음부터 "학습 메모리는 왜
추론의 몇 배인가"(b14), "활성값 체크포인팅은 무엇을 아끼나" 같은 질문이 저절로 풀립니다.

---

## 1. 뉴런과 층

뉴런 하나 = 입력의 가중합 + 편향 → 활성화 함수. `y = f(w·x + b)`.
층(layer) = 뉴런 여러 개 = 행렬곱 한 번: `Y = f(XW + b)`.

**비선형 활성화가 왜 필요한가**: 선형 함수를 아무리 겹쳐도 선형입니다(`W2(W1x) = (W2W1)x`). 비선형을 끼워야
층을 쌓는 의미가 생기고, 충분히 넓은 2층 신경망은 어떤 연속 함수든 근사할 수 있습니다(universal approximation).

| 활성화 | 식 | 쓰이는 곳 |
|---|---|---|
| ReLU | max(0, x) | CNN, 초기 트랜스포머 |
| GELU | x·Φ(x) | BERT, GPT-2 |
| SiLU (Swish) | x·σ(x) | **SwiGLU의 재료 — Llama, Qwen** |
| tanh, sigmoid | | 게이트, 오래된 RNN |

**SwiGLU**: `FFN(x) = (SiLU(xW_gate) ⊙ xW_up) W_down`. 행렬이 3개라서 Qwen2.5-7B의 FFN 파라미터가
`3 × hidden × ffn`입니다(b07에서 셉니다).

## 2. 역전파 (backpropagation)

순전파: 입력 → 층1 → 층2 → 손실. 각 단계의 중간값(활성값)을 **저장해 둡니다**.
역전파: 손실의 기울기를 출력 쪽에서 입력 쪽으로, 연쇄 법칙으로 한 층씩 거꾸로 전달합니다.

```
Z1 = X W1 + b1      A1 = tanh(Z1)      Z2 = A1 W2 + b2      P = softmax(Z2)      L = CE(P, Y)

dZ2 = (P - Y) / N                       ← softmax+CE의 마법 같은 결과 (연습 1)
dW2 = A1ᵀ dZ2       db2 = Σ dZ2
dA1 = dZ2 W2ᵀ
dZ1 = dA1 ⊙ (1 - A1²)                   ← tanh의 미분
dW1 = Xᵀ dZ1        db1 = Σ dZ1
```

**저장해 둔 A1이 역전파에 다시 쓰인다**는 것에 주목하세요. 이게 학습 메모리가 큰 이유이고,
"활성값 체크포인팅"은 이걸 버렸다가 역전파 때 다시 계산해서 메모리를 아끼는 기법입니다.
추론에서는 역전파가 없으니 활성값을 저장할 필요가 없습니다 — 대신 **KV 캐시**를 저장합니다.

## 3. softmax + cross-entropy의 기울기

로짓 z에 softmax를 씌운 p, 정답 원-핫 y에 대해 `L = -Σ y log p`의 기울기는 **`∂L/∂z = p - y`**.
"예측 확률에서 정답을 뺀 것". 이렇게 깔끔해서 둘을 항상 붙여서 구현합니다(PyTorch `F.cross_entropy`는
로짓을 받습니다).

### 연습 1 — `my_softmax_ce(logits, labels)` → (평균 손실, 로짓에 대한 기울기)
`labels`는 정수 클래스 배열입니다. 기울기는 배치 평균이므로 `/N`.
"""),
        setup(BOOTSTRAP),
        setup(r"""
import numpy as np
rng = np.random.default_rng(0)

def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

X_XOR = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
Y_XOR = np.array([0, 1, 1, 0])
print("XOR:", X_XOR.tolist(), "->", Y_XOR.tolist())
"""),
        exercise(r'''
def my_softmax_ce(logits, labels):
    # TODO: p = softmax(logits); loss = -mean(log p[정답]); grad = (p - onehot)/N
    raise NotImplementedError
'''),
        test(r'''
z = rng.standard_normal((5, 4)); lab = np.array([0, 3, 1, 1, 2])
loss, g = my_softmax_ce(z, lab)
eps = 1e-6
for i in range(5):
    for j in range(4):
        zp = z.copy(); zp[i, j] += eps; zm = z.copy(); zm[i, j] -= eps
        num = (my_softmax_ce(zp, lab)[0] - my_softmax_ce(zm, lab)[0]) / (2 * eps)
        assert abs(num - g[i, j]) < 1e-6
assert abs(my_softmax_ce(np.zeros((1, 4)), np.array([2]))[0] - np.log(4)) < 1e-12, "균등 예측이면 log(클래스 수)"
print("연습 1 통과 — 기울기 검사(gradient check) 성공")
'''),
        md(r"""
### 연습 2 — XOR를 2층 신경망으로

XOR는 선 하나로 나눌 수 없는 가장 유명한 문제입니다(1969년 Minsky가 단층 퍼셉트론의 한계로 지적).
은닉층 하나면 풀립니다. 위의 역전파 식을 그대로 코드로 옮기세요.

- 구조: 2 → 8 (tanh) → 2 (softmax). 가중치 초기화는 `rng = np.random.default_rng(seed)`,
  `W1 = rng.standard_normal((2, 8))`, `W2 = rng.standard_normal((8, 2))`, 편향은 0.
- 학습률 1.0, 2,000 스텝, 전체 배치(4개).
- 반환: (최종 정확도, 손실 기록)
"""),
        exercise(r'''
def my_train_xor(seed=0, hidden=8, lr=1.0, steps=2000):
    rng = np.random.default_rng(seed)
    W1 = rng.standard_normal((2, hidden)); b1 = np.zeros(hidden)
    W2 = rng.standard_normal((hidden, 2)); b2 = np.zeros(2)
    hist = []
    for _ in range(steps):
        # TODO: 순전파 -> my_softmax_ce -> 역전파 -> 갱신
        raise NotImplementedError
    # TODO: 정확도 계산
    raise NotImplementedError
'''),
        test(r'''
acc, hist = my_train_xor()
assert acc == 1.0, f"XOR 4개를 다 맞혀야 합니다: {acc}"
assert hist[-1] < 0.05 and hist[0] > 0.3
print(f"연습 2 통과 — 손실 {hist[0]:.3f} -> {hist[-1]:.4f}, 정확도 {acc:.0%}")
'''),
        md(r"""
## 4. 옵티마이저 — SGD에서 Adam까지

- **SGD**: `w -= lr·g`.
- **모멘텀**: 기울기의 이동평균으로 관성을 줌. 골짜기에서 진동이 줄어듦.
- **Adam**: 기울기의 1차 모멘트 m(평균)과 2차 모멘트 v(제곱 평균)를 파라미터마다 따로 들고, `m/√v`로
  파라미터별 학습률을 자동 조정. **AdamW**는 weight decay를 기울기와 분리해서 적용한 버전 — LLM 학습의 표준.

```
m = β1·m + (1-β1)·g          v = β2·v + (1-β2)·g²
m̂ = m/(1-β1ᵗ)                v̂ = v/(1-β2ᵗ)          ← 초반에 0으로 쏠린 것을 보정 (bias correction)
w = w - lr · m̂ / (√v̂ + ε)
```

**메모리 관점**: Adam은 파라미터마다 m, v 두 개를 FP32로 더 들고 다닙니다 → 파라미터당 8바이트 추가.
7B 모델이면 옵티마이저 상태만 56 GB. 그래서 학습은 추론보다 메모리를 몇 배 더 씁니다(b14).

### 연습 3 — `my_adam_step(w, g, m, v, t, lr, b1=0.9, b2=0.999, eps=1e-8)` → (w, m, v)
`t`는 1부터 시작하는 스텝 번호입니다.
"""),
        exercise(r'''
def my_adam_step(w, g, m, v, t, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
w = np.array([1.0, -2.0, 3.0]); g = np.array([0.5, -10.0, 1e-3])
w1, m1, v1 = my_adam_step(w, g, np.zeros(3), np.zeros(3), t=1, lr=0.01)
# 첫 스텝: 보정 후 m̂=g, v̂=g² 이므로 이동량은 기울기 크기와 무관하게 ≈ lr
assert np.allclose(w - w1, 0.01 * np.sign(g), atol=1e-6), w - w1
assert np.allclose(m1, 0.1 * g) and np.allclose(v1, 0.001 * g ** 2)
w2, _, _ = my_adam_step(w1, g, m1, v1, t=2, lr=0.01)
assert np.allclose(w1 - w2, 0.01 * np.sign(g), atol=1e-6), "같은 기울기가 계속되면 계속 lr만큼"
print("연습 3 통과 — Adam의 첫 스텝은 '부호 × 학습률'입니다. 기울기 크기에 둔감한 이유.")
'''),
        md(r"""
## 5. 정규화 층 — LayerNorm과 RMSNorm

깊은 신경망은 층을 지날수록 값의 크기가 커지거나 작아져서 학습이 불안정해집니다(기울기 소실/폭발).
정규화 층이 각 토큰 벡터의 크기를 일정하게 맞춥니다.

- **LayerNorm**: `(x - 평균) / 표준편차 × γ + β`
- **RMSNorm**: `x / √(mean(x²) + ε) × γ` — 평균을 빼지 않아서 더 싸고, 성능은 비슷. **Llama, Qwen이 씀.**

트랜스포머는 **잔차 연결(residual)** `x + f(x)`와 정규화를 함께 써서 수십~수백 층을 쌓습니다.
현대 LLM은 정규화를 블록 **앞**에 둡니다(pre-norm) — 학습이 더 안정적입니다.

### 연습 4 — `my_rmsnorm(x, gamma, eps=1e-6)` (마지막 축 기준)
"""),
        exercise(r'''
def my_rmsnorm(x, gamma, eps=1e-6):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
x = rng.standard_normal((3, 16)) * 50
y = my_rmsnorm(x, np.ones(16))
assert np.allclose(np.sqrt((y ** 2).mean(-1)), 1, atol=1e-6), "출력의 RMS는 1"
assert np.allclose(my_rmsnorm(x, 2 * np.ones(16)), 2 * y)
assert np.allclose(my_rmsnorm(10 * x, np.ones(16)), y, atol=1e-6), "입력 크기에 불변"
print("연습 4 통과")
'''),
        md(r"""
## 현업 메모

- **초기화**: 가중치를 너무 크게 시작하면 활성값이 폭발, 너무 작으면 소실. Xavier/He 초기화는 층의 입출력 크기에 맞춰
  분산을 정합니다. 위 XOR는 작아서 표준정규로도 됩니다.
- **혼합 정밀도 학습**: 순전파·역전파는 BF16, 가중치 원본과 Adam 상태는 FP32. **gradient clipping**(기울기 노름 상한)과
  **학습률 워밍업**은 LLM 학습이 초반에 터지지 않게 하는 표준 장치입니다.
- **자동 미분**: PyTorch는 순전파 때 계산 그래프를 기록하고 `loss.backward()`로 위의 연습 2를 자동으로 합니다.
  `torch.no_grad()` / `torch.inference_mode()`는 이 기록을 끄는 것 — **추론 서버에서 반드시** 켭니다(메모리·속도).

## 면접에서 이걸 어떻게 쓰나

**Q. 역전파를 설명해 보세요.**
> 순전파에서 각 층의 중간값을 저장해 두고, 손실의 기울기를 출력에서 입력 방향으로 연쇄 법칙으로 전달하면서
> 각 파라미터의 기울기를 구하는 방법입니다. 저장한 중간값이 역전파에 다시 쓰이기 때문에 학습은 추론보다
> 메모리를 많이 쓰고, 활성값 체크포인팅은 그걸 다시 계산하는 대신 메모리를 아낍니다.

**Q. Adam이 SGD보다 나은 점과 비용은?**
> 파라미터마다 기울기의 평균과 분산을 추적해서 학습률을 자동으로 조정하므로 하이퍼파라미터에 덜 민감하고
> 빨리 수렴합니다. 대신 파라미터당 상태 두 개를 FP32로 들고 있어 8바이트가 더 듭니다.
"""),
        md("### 답안"),
        solution(r'''
def my_softmax_ce(logits, labels):
    n = logits.shape[0]
    p = softmax(logits)
    loss = -np.mean(np.log(p[np.arange(n), labels]))
    g = p.copy()
    g[np.arange(n), labels] -= 1
    return float(loss), g / n


def my_train_xor(seed=0, hidden=8, lr=1.0, steps=2000):
    rng = np.random.default_rng(seed)
    W1 = rng.standard_normal((2, hidden)); b1 = np.zeros(hidden)
    W2 = rng.standard_normal((hidden, 2)); b2 = np.zeros(2)
    hist = []
    for _ in range(steps):
        A1 = np.tanh(X_XOR @ W1 + b1)
        Z2 = A1 @ W2 + b2
        loss, dZ2 = my_softmax_ce(Z2, Y_XOR)
        hist.append(loss)
        dW2 = A1.T @ dZ2; db2 = dZ2.sum(0)
        dZ1 = (dZ2 @ W2.T) * (1 - A1 ** 2)
        dW1 = X_XOR.T @ dZ1; db1 = dZ1.sum(0)
        W1 -= lr * dW1; b1 -= lr * db1; W2 -= lr * dW2; b2 -= lr * db2
    pred = (np.tanh(X_XOR @ W1 + b1) @ W2 + b2).argmax(1)
    return float((pred == Y_XOR).mean()), hist


def my_adam_step(w, g, m, v, t, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g ** 2
    m_hat = m / (1 - b1 ** t)
    v_hat = v / (1 - b2 ** t)
    return w - lr * m_hat / (np.sqrt(v_hat) + eps), m, v


def my_rmsnorm(x, gamma, eps=1e-6):
    return x / np.sqrt((x ** 2).mean(axis=-1, keepdims=True) + eps) * gamma
'''),
    ]
    return write("b05_neural_nets_backprop.ipynb", "신경망과 역전파", cells)


# ---------------------------------------------------------------------------
def b06():
    cells = [
        md(r"""
# b06. 토큰, 임베딩, 언어 모델 — LLM은 "다음 토큰 맞히기" 기계다
""" + HEADER + day_plan(6, "약 3시간", [
            "1~2절: 토크나이저와 BPE (한국어가 왜 토큰을 더 먹나)",
            "연습 1: BPE 병합을 직접 구현",
            "3~4절 + 연습 2: 언어 모델의 정의, 바이그램 LM과 perplexity",
            "5절 + 연습 3: 샘플링 (temperature, top-p)",
            "6절: 사전학습 → SFT → RLHF/DPO, 챗 템플릿",
            "면접 질문 + interview/qa_ai_basics.md의 LLM 파트 소리 내어 답하기",
        ]) + r"""
### 왜 이걸 하나

이 프로젝트의 모든 숫자는 "토큰당"입니다 — 토큰당 KV 바이트, 토큰당 디코드 시간, 블록당 512토큰.
**토큰이 뭔지 정확히** 알아야 "프롬프트 7,884토큰"이 얼마나 긴 글인지, 왜 같은 시스템 프롬프트가
**같은 토큰 열**이 되어 캐시가 재사용되는지 설명할 수 있습니다.

---

## 1. 토큰이란

모델은 글자를 직접 보지 않고, 글을 **토큰 ID의 나열**로 바꿔서 봅니다.

- 단어 단위: 어휘가 너무 많고 처음 보는 단어를 못 다룸.
- 글자 단위: 어휘는 작지만 문장이 너무 길어짐 → 어텐션 비용이 길이의 제곱.
- **서브워드(subword)** 단위: 자주 나오는 조각은 한 토큰, 드문 단어는 조각으로. 현대 LLM의 표준.
  "unbelievable" → "un" + "believ" + "able".

대략 영어 1토큰 ≈ 0.75단어 ≈ 4글자. **한국어는 같은 의미에 토큰이 더 많이 듭니다** — 어휘가 영어 중심으로
만들어져서 한글 음절이 자주 쪼개지기 때문입니다. 같은 문서라도 KV 캐시를 더 많이 쓰고, API 비용도 더 듭니다.

## 2. BPE (Byte Pair Encoding)

1. 모든 단어를 글자(또는 바이트)로 쪼갭니다.
2. 코퍼스 전체에서 **가장 자주 붙어 나오는 인접 쌍**을 찾아 하나로 합칩니다.
3. 원하는 어휘 크기가 될 때까지 반복합니다.

GPT 계열, Llama 3, Qwen은 **바이트 수준 BPE**를 씁니다(처음부터 바이트 256개로 시작해서 어떤 문자열도
표현 가능). Qwen2.5의 어휘는 약 15만 2천 개입니다.

### 연습 1 — `my_bpe_merges(word_counts, num_merges)`
- 입력: `{"low": 5, ...}` (단어 → 빈도). 각 단어를 글자 튜플로 시작합니다(끝 표시는 생략).
- 매 단계: 모든 단어의 인접 쌍 빈도를 (단어 빈도로 가중해서) 세고, 최빈 쌍을 합칩니다.
  **동률이면 사전순으로 가장 작은 쌍**을 고릅니다(결과가 결정론적이도록).
- 반환: 병합한 쌍의 리스트 `[('e', 's'), ('es', 't'), ...]`
"""),
        setup(BOOTSTRAP),
        setup(r"""
import numpy as np
from collections import Counter
CORPUS = {"low": 5, "lower": 2, "newest": 6, "widest": 3}

def softmax(z):
    z = np.asarray(z, dtype=float)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)
print("코퍼스:", CORPUS)
"""),
        exercise(r'''
def my_bpe_merges(word_counts, num_merges):
    words = {tuple(w): c for w, c in word_counts.items()}
    merges = []
    for _ in range(num_merges):
        # TODO: 쌍 빈도 세기 -> 최빈(동률이면 사전순 최소) -> 모든 단어에서 합치기
        raise NotImplementedError
    return merges
'''),
        test(r'''
m = my_bpe_merges(CORPUS, 5)
assert m[0] == ("e", "s"), "e-s와 s-t가 9로 동률 -> 사전순으로 e-s"
assert m[1] == ("es", "t")
assert m[2:4] == [("l", "o"), ("lo", "w")]
assert m[4] == ("e", "w")
print("연습 1 통과 —", m)
'''),
        md(r"""
## 3. 언어 모델의 정의

언어 모델은 **앞의 토큰들이 주어졌을 때 다음 토큰의 확률 분포**를 내는 함수입니다.

```
P(문장) = P(t1) × P(t2 | t1) × P(t3 | t1, t2) × ...
```

학습은 "실제 다음 토큰에 높은 확률을 주도록" cross-entropy를 줄이는 것(b04, b05)이고, 문장의 모든 위치에서
동시에 학습합니다(teacher forcing — 정답 앞부분을 입력으로 넣음). **생성**은 이 분포에서 하나를 뽑아 뒤에 붙이고
다시 넣는 것을 반복하는 것입니다(b08) — 이 반복이 KV 캐시가 필요한 이유입니다.

**Perplexity(PPL)** = `exp(평균 cross-entropy)`. "모델이 매 위치에서 평균 몇 개의 후보 사이에서 헷갈리나".
균등하게 찍으면 어휘 크기 V, 완벽하면 1. 양자화(b14) 후 품질 저하를 볼 때 가장 먼저 재는 숫자입니다.

## 4. 가장 단순한 언어 모델 — 바이그램

"바로 앞 토큰 하나만 보고 다음을 예측". 세어서 나누면 됩니다. 한 번도 안 나온 쌍에 확률 0을 주면 PPL이 무한대가
되므로 모든 칸에 1을 더합니다(add-one smoothing).

### 연습 2
- `my_bigram(tokens, V)`: V×V 행렬 `P[a, b] = P(다음=b | 현재=a)`, add-one smoothing.
- `my_perplexity(P, tokens)`: 두 번째 토큰부터 `exp(-mean log P[prev, cur])`.
"""),
        exercise(r'''
def my_bigram(tokens, V):
    # TODO
    raise NotImplementedError


def my_perplexity(P, tokens):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
V = 5
uniform = np.full((V, V), 1 / V)
assert abs(my_perplexity(uniform, [0, 1, 2, 3, 4, 0]) - V) < 1e-9, "균등 예측의 PPL은 어휘 크기"
seq = [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2]
P = my_bigram(seq, V)
assert np.allclose(P.sum(1), 1)
assert P[0, 1] == (4 + 1) / (4 + V)
ppl = my_perplexity(P, seq)
assert 1 < ppl < 2.5, f"패턴이 뚜렷하면 PPL이 작다: {ppl}"
print(f"연습 2 통과 — 균등 PPL {V}, 학습된 바이그램 PPL {ppl:.2f}")
'''),
        md(r"""
## 5. 샘플링 — 확률에서 토큰 하나를 고르는 법

- **Greedy**: 항상 최댓값. 결정론적이지만 반복에 빠지기 쉬움.
- **Temperature T**: 로짓을 T로 나눈 뒤 softmax. T<1이면 뾰족(보수적), T>1이면 평평(창의적), T→0이면 greedy.
- **Top-k**: 상위 k개만 남기고 재정규화.
- **Top-p (nucleus)**: 확률을 큰 순으로 더해 p를 처음 넘는 지점까지만 남김. 분포 모양에 따라 후보 수가 자동 조절.

서빙 관점: 샘플링은 마지막 로짓(어휘 15만 개)에 대한 작은 연산이라 TPOT에 거의 영향이 없습니다. 그래서 이 프로젝트는
vLLM 측정 때 샘플러 문제(D-13)를 우회해도 측정에 손해가 없다고 판단했습니다.

### 연습 3
- `my_temperature_probs(logits, T)`
- `my_top_p(probs, p)`: 남긴 토큰만 재정규화한 확률 벡터(나머지는 0). 최소한 1개는 남깁니다.
"""),
        exercise(r'''
def my_temperature_probs(logits, T):
    # TODO
    raise NotImplementedError


def my_top_p(probs, p):
    # TODO: 내림차순 정렬 -> 누적합 -> p를 처음 넘는 위치까지 포함
    raise NotImplementedError
'''),
        test(r'''
z = np.array([2.0, 1.0, 0.5, -1.0])
assert np.allclose(my_temperature_probs(z, 1.0), softmax(z))
assert my_temperature_probs(z, 0.01)[0] > 0.999, "T->0이면 greedy"
assert np.allclose(my_temperature_probs(z, 1e6), 0.25, atol=1e-4), "T->무한대면 균등"
probs = np.array([0.5, 0.3, 0.15, 0.05])
assert np.allclose(my_top_p(probs, 0.75), [0.5 / 0.8, 0.3 / 0.8, 0, 0])
assert np.allclose(my_top_p(probs, 0.01), [1, 0, 0, 0]), "최소 1개"
print("연습 3 통과")
'''),
        md(r"""
## 6. 임베딩, 그리고 LLM이 만들어지는 3단계

**임베딩**: 토큰 ID → 벡터. 크기 V × hidden인 표에서 한 행을 꺼내는 것(lookup)입니다.
Qwen2.5-7B: 152,064 × 3,584 = **5억 4,500만 파라미터**가 입력 임베딩, 같은 크기가 출력층(lm_head)에도 있습니다
(이 모델은 두 개를 공유하지 않음, `tie_word_embeddings=false`). 7.6B 중 1.09B가 어휘 관련입니다.

**LLM이 만들어지는 과정**
1. **사전학습(pretraining)**: 수조 토큰의 텍스트로 다음 토큰 예측. 지식과 언어 능력.
2. **SFT (지도 미세조정)**: 질문-좋은 답 쌍으로 학습. 지시를 따르는 능력. "-Instruct" 모델.
3. **선호 정렬(RLHF / DPO)**: 사람이 더 좋다고 고른 답 쪽으로. 안전성과 유용성.

**챗 템플릿**: 대화는 `<|im_start|>system ... <|im_end|><|im_start|>user ...` 같은 특수 토큰으로 감싼 하나의
긴 토큰 열입니다. 그래서 **같은 시스템 프롬프트로 시작하는 모든 요청은 앞부분 토큰이 완전히 같고**, 그 부분의 KV를
재사용할 수 있습니다 — 이것이 prefix caching(b12)의 출발점입니다.

## 현업 메모

- 문맥 길이(context window)는 모델이 학습한 위치 범위입니다. Qwen2.5-7B는 32K(설정에 따라 128K 확장).
  긴 문맥 = 더 많은 KV = 더 많은 메모리(b09).
- 토큰 수 = 비용. 상용 API는 입력/출력 토큰으로 과금하고, **캐시된 입력 토큰은 할인**해 줍니다 — prefix caching이
  사업적으로도 의미 있다는 증거입니다.
- `tokenizer.apply_chat_template()`을 쓰지 않고 문자열을 직접 이어 붙이면 미묘하게 다른 토큰이 나와서 캐시 재사용이 깨질 수 있습니다.

## 면접에서 이걸 어떻게 쓰나

**Q. 토크나이저는 왜 서브워드를 쓰나요?**
> 단어 단위는 어휘가 너무 크고 처음 보는 단어를 못 다루고, 글자 단위는 시퀀스가 길어져 어텐션 비용이 커집니다.
> 서브워드는 자주 나오는 조각을 한 토큰으로 묶어 둘의 균형을 잡습니다. BPE는 최빈 인접 쌍을 반복해서 합쳐 어휘를 만듭니다.

**Q. Perplexity는 무엇인가요?**
> 평균 cross-entropy의 지수로, 모델이 매 위치에서 평균 몇 개의 후보 사이에서 헷갈리는지를 뜻합니다. 낮을수록 좋고,
> 균등 예측이면 어휘 크기와 같습니다. 같은 토크나이저끼리만 비교할 수 있다는 점을 주의해야 합니다.
"""),
        md("### 답안"),
        solution(r'''
def my_bpe_merges(word_counts, num_merges):
    words = {tuple(w): c for w, c in word_counts.items()}
    merges = []
    for _ in range(num_merges):
        pairs = Counter()
        for sym, c in words.items():
            for a, b in zip(sym, sym[1:]):
                pairs[(a, b)] += c
        if not pairs:
            break
        best = min(pairs, key=lambda p: (-pairs[p], p))
        merges.append(best)
        new = {}
        for sym, c in words.items():
            out, i = [], 0
            while i < len(sym):
                if i + 1 < len(sym) and (sym[i], sym[i + 1]) == best:
                    out.append(sym[i] + sym[i + 1]); i += 2
                else:
                    out.append(sym[i]); i += 1
            new[tuple(out)] = new.get(tuple(out), 0) + c
        words = new
    return merges


def my_bigram(tokens, V):
    C = np.ones((V, V))
    for a, b in zip(tokens, tokens[1:]):
        C[a, b] += 1
    return C / C.sum(axis=1, keepdims=True)


def my_perplexity(P, tokens):
    lp = [np.log(P[a, b]) for a, b in zip(tokens, tokens[1:])]
    return float(np.exp(-np.mean(lp)))


def my_temperature_probs(logits, T):
    return softmax(np.asarray(logits, dtype=float) / T)


def my_top_p(probs, p):
    probs = np.asarray(probs, dtype=float)
    order = np.argsort(-probs)
    cum = np.cumsum(probs[order])
    k = int(np.searchsorted(cum, p) + 1)
    keep = order[:max(1, k)]
    out = np.zeros_like(probs)
    out[keep] = probs[keep]
    return out / out.sum()
'''),
    ]
    return write("b06_tokens_language_models.ipynb", "토큰과 언어 모델", cells)


# ---------------------------------------------------------------------------
def b07():
    cells = [
        md(r"""
# b07. 어텐션과 트랜스포머 — Q, K, V가 무엇이고 KV는 왜 남겨 두나
""" + HEADER + day_plan(7, "약 3.5시간", [
            "1~2절: 어텐션의 직관 (검색 엔진 비유), 수식 한 줄",
            "연습 1: 단일 헤드 causal 어텐션을 넘파이로",
            "3절 + 연습 2: 멀티헤드와 GQA (KV 헤드를 줄이면 KV 캐시가 준다)",
            "4절 + 연습 3: Qwen2.5-7B의 파라미터 76억 개를 한 자리까지 직접 세기",
            "5절: 위치 정보(RoPE), FlashAttention, 연산량",
            "1주차 복습: b01~b07의 '면접 질문'을 전부 소리 내어 답하기",
        ]) + r"""
### 왜 이걸 하나

**KV 캐시의 K와 V가 바로 여기서 나옵니다.** 오늘이 끝나면 "왜 K와 V는 저장하고 Q는 저장하지 않나",
"GQA가 왜 KV 캐시를 줄이나", "왜 KV 캐시 크기가 레이어 수에 비례하나"를 그림 없이 설명할 수 있습니다.
면접에서 LLM 직무라면 거의 100% 나오는 주제입니다.

---

## 1. 어텐션의 직관 — 검색 엔진

문장 "그 동물은 길을 건너지 않았다, 왜냐하면 **그것**은 너무 피곤했기 때문이다"에서 "그것"이 무엇인지 알려면
앞의 단어들을 **훑어보고 관련 있는 것에 집중**해야 합니다.

각 토큰이 세 개의 벡터를 만듭니다.
- **Query (Q)**: "나는 지금 무엇을 찾고 있나" — 검색어
- **Key (K)**: "나는 이런 내용을 담고 있다" — 문서의 색인
- **Value (V)**: "나를 고르면 이 정보를 준다" — 문서의 본문

현재 토큰의 Q와 모든 이전 토큰의 K를 내적 → 관련도 점수 → softmax로 가중치 → V들의 가중합.

```
Attention(Q, K, V) = softmax( Q Kᵀ / √d  +  마스크 ) V
```

- **√d로 나누는 이유**: 차원 d가 크면 내적 값이 커져 softmax가 한 곳에 몰리고 기울기가 사라집니다.
- **Causal 마스크**: 언어 모델은 미래를 보면 안 되므로, 자기보다 뒤 위치의 점수를 -∞로 만듭니다.

### 여기서 KV 캐시가 나옵니다
새 토큰을 하나 생성할 때 필요한 건 **새 토큰의 Q 하나**와 **지금까지 모든 토큰의 K, V**입니다.
과거 토큰의 K, V는 causal 마스크 덕분에 미래 토큰이 와도 **변하지 않습니다.** 그러니 매번 다시 계산하지 않고
저장해 둡니다. 과거 토큰의 Q는 다시 쓸 일이 없으니 저장하지 않습니다. **이것이 "KV" 캐시인 이유입니다.**

### 연습 1 — `my_attention(Q, K, V, causal=True)`
모양: Q (Tq, d), K (Tk, d), V (Tk, dv). causal일 때 Tq == Tk라고 가정하고, i번째 쿼리는 0..i 키만 봅니다.
"""),
        setup(BOOTSTRAP),
        setup(r"""
import numpy as np
rng = np.random.default_rng(0)

def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)
print("준비 완료")
"""),
        exercise(r'''
def my_attention(Q, K, V, causal=True):
    # TODO: 점수 = Q @ K.T / sqrt(d) -> (causal이면 위쪽 삼각형 -inf) -> softmax -> @ V
    raise NotImplementedError
'''),
        test(r'''
T, d = 6, 8
Q = rng.standard_normal((T, d)); K = rng.standard_normal((T, d)); V = rng.standard_normal((T, d))
out = my_attention(Q, K, V)
assert out.shape == (T, d)
assert np.allclose(out[0], V[0]), "첫 토큰은 자기 자신만 볼 수 있다"
# 반복문으로 만든 기준 구현과 비교
for i in range(T):
    s = Q[i] @ K[: i + 1].T / np.sqrt(d)
    w = np.exp(s - s.max()); w /= w.sum()
    assert np.allclose(out[i], w @ V[: i + 1])
# 미래를 바꿔도 과거 출력은 안 변한다 = 과거의 K, V를 캐시해도 된다는 근거
K2, V2 = K.copy(), V.copy(); K2[-1] += 100; V2[-1] -= 100
assert np.allclose(my_attention(Q, K2, V2)[:-1], out[:-1])
print("연습 1 통과 — 미래 토큰은 과거 출력에 영향을 주지 않습니다. 그래서 KV를 캐시할 수 있습니다.")
'''),
        md(r"""
## 3. 멀티헤드, MQA, GQA

**멀티헤드**: 어텐션을 작은 차원(head_dim, 보통 128)으로 여러 개(헤드) 병렬로 돌리고 이어 붙입니다.
헤드마다 다른 관계(문법, 지시 대상, 위치 등)를 봅니다.

| 방식 | Q 헤드 | K/V 헤드 | KV 캐시 | 예 |
|---|---|---|---|---|
| MHA (Multi-Head) | H | H | 1× | GPT-2, Llama-1 |
| **GQA** (Grouped-Query) | H | G (H의 약수) | G/H | **Llama-3, Qwen2.5 (28:4 → 1/7)**, Qwen3-8B (32:8 → 1/4) |
| MQA (Multi-Query) | H | 1 | 1/H | PaLM, Falcon |
| MLA (Multi-head Latent) | H | 압축된 잠재 벡터 | 훨씬 작음 | DeepSeek-V2/V3 |

GQA는 Q 헤드 여러 개가 K/V 헤드 하나를 **공유**합니다. 품질은 MHA에 가깝고 KV 캐시는 몇 배 작습니다.
디코드는 매 스텝 KV를 읽으므로(b10) KV가 작아지면 **용량과 속도가 동시에** 좋아집니다.

### 연습 2 — `my_gqa(x, Wq, Wk, Wv, n_q, n_kv)`
- x: (T, D). Wq: (D, n_q·hd), Wk, Wv: (D, n_kv·hd). 출력: (T, n_q·hd) (출력 투영 Wo는 생략)
- Q 헤드 h는 K/V 헤드 `h // (n_q // n_kv)`를 씁니다. 각 헤드에 `my_attention`(causal) 적용 후 이어 붙이기.
"""),
        exercise(r'''
def my_gqa(x, Wq, Wk, Wv, n_q, n_kv):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
T, D, hd = 5, 16, 4
x = rng.standard_normal((T, D))
Wq = rng.standard_normal((D, 4 * hd)); Wk = rng.standard_normal((D, 2 * hd)); Wv = rng.standard_normal((D, 2 * hd))
out = my_gqa(x, Wq, Wk, Wv, n_q=4, n_kv=2)
assert out.shape == (T, 4 * hd)
# GQA = K/V 헤드를 복제해서 만든 MHA와 정확히 같다
Wk_rep = np.concatenate([Wk[:, 0:hd], Wk[:, 0:hd], Wk[:, hd:2*hd], Wk[:, hd:2*hd]], axis=1)
Wv_rep = np.concatenate([Wv[:, 0:hd], Wv[:, 0:hd], Wv[:, hd:2*hd], Wv[:, hd:2*hd]], axis=1)
assert np.allclose(out, my_gqa(x, Wq, Wk_rep, Wv_rep, n_q=4, n_kv=4))
print("연습 2 통과 — KV 헤드 2개를 Q 헤드 4개가 나눠 씁니다. 저장할 K/V는 절반.")
'''),
        md(r"""
## 4. 트랜스포머 블록과 파라미터 세기

Qwen2.5-7B 같은 디코더 전용(decoder-only) LLM의 블록 하나:

```
h = x + Attention(RMSNorm(x))          # Q,K,V,O 투영 4개
y = h + SwiGLU_FFN(RMSNorm(h))         # gate, up, down 3개
```

이 블록이 28번 반복되고, 앞에 임베딩, 뒤에 최종 RMSNorm과 lm_head가 붙습니다.

Qwen2.5-7B 설정 (`config.json`): hidden 3584, 레이어 28, Q 헤드 28, KV 헤드 4, head_dim 128,
FFN 18944, 어휘 152064, **Q·K·V 투영에만 편향(bias) 있음**, 임베딩과 lm_head는 공유하지 않음.

### 연습 3 — `my_param_count(...)`
레이어당: q(hidden×Hq·d + 편향), k, v(hidden×Hkv·d + 편향), o(Hq·d×hidden, 편향 없음),
FFN 3×hidden×ffn, RMSNorm 2개(각 hidden). 전체: 레이어×L + 임베딩(V×hidden) + lm_head(공유 안 하면 V×hidden)
+ 최종 RMSNorm(hidden).

**정답은 7,615,616,512입니다.** 한 자리도 틀리지 않아야 합니다. 이 숫자 × 2바이트가 두 장비에서 실측한
가중치 15,231,233,024 바이트입니다.
"""),
        exercise(r'''
def my_param_count(hidden, layers, n_q, n_kv, head_dim, ffn, vocab, qkv_bias=True, tied=False):
    # TODO
    raise NotImplementedError


def my_kv_bytes_per_token(layers, n_kv, head_dim, dtype_bytes=2):
    # TODO: K와 V, 레이어마다
    raise NotImplementedError
'''),
        test(r'''
n = my_param_count(3584, 28, 28, 4, 128, 18944, 152064)
assert n == 7_615_616_512, f"{n:,}"
assert my_kv_bytes_per_token(28, 4, 128) == 57_344, "Qwen2.5-7B: 56 KiB/토큰 (두 장비 실측과 같음)"
assert my_kv_bytes_per_token(36, 8, 128) == 147_456, "Qwen3-8B: 144 KiB/토큰"
mha = my_kv_bytes_per_token(28, 28, 128)
print(f"연습 3 통과 — 7,615,616,512개. GQA가 없었다면 KV는 {mha // 1024} KiB/토큰 (7배)")
'''),
        md(r"""
## 5. 위치, 연산량, FlashAttention

**위치 정보**: 어텐션 자체는 순서를 모릅니다(집합 연산). **RoPE**(Rotary Position Embedding)는 Q와 K 벡터를 위치에
비례하는 각도로 회전시켜, 내적이 **상대 거리**에 따라 달라지게 합니다. Llama·Qwen의 표준이고, RoPE 스케일링(YaRN 등)으로
학습보다 긴 문맥으로 늘립니다. **K는 RoPE가 적용된 상태로 캐시**됩니다.

**연산량 (토큰 하나당)**
- 행렬곱 부분: 약 **2 × 파라미터 수** FLOPs (7.6B 모델 ≈ 15 GFLOP/토큰). 임베딩 lookup은 곱셈이 아니라 빼는 게 정확합니다.
- 어텐션 점수 부분: 레이어당 약 `4 × 문맥 길이 × (Hq·d)` — **문맥이 길수록 커집니다.** prefill 전체로는 길이의 **제곱**.
  그래서 긴 프롬프트를 다시 계산하는 비용이 제곱으로 늘고, 캐시해 둔 KV를 복원하는 비용(선형)이 점점 더 이득이 됩니다(b13).

**FlashAttention**: T×T 점수 행렬을 GPU 메인 메모리에 쓰지 않고, 작은 타일로 쪼개 SRAM(b02의 공유 메모리) 안에서
softmax까지 끝내는 기법. 연산량은 같지만 **메모리 이동을 줄여서** 빠릅니다(IO-aware). "연산이 아니라 메모리 이동이
병목"이라는 이 프로젝트의 주제가 커널 수준에서도 똑같이 나타나는 사례입니다. PyTorch의 SDPA가 이걸 자동으로 고릅니다.
(Orin의 구버전 스택은 SDPA를 못 써서 eager 어텐션으로 쟀고, 그래서 긴 문맥 수치는 장비 비교에서 뺐습니다 — O-12.)

## 1주차 정리 — 이 문장을 막힘없이 말할 수 있으면 됩니다

> LLM은 토큰을 벡터로 바꾼 뒤 트랜스포머 블록을 수십 번 통과시켜 다음 토큰의 확률을 냅니다. 블록마다 어텐션이
> 이전 모든 토큰의 Key와 Value를 참조하는데, 과거 토큰의 K·V는 바뀌지 않으므로 저장해 두고 재사용하는 것이
> KV 캐시입니다. 크기는 2 × 레이어 × KV헤드 × head_dim × 바이트 × 토큰 수이고, Qwen2.5-7B는 토큰당 56 KiB입니다.

## 면접에서 이걸 어떻게 쓰나

**Q. 어텐션에서 √d로 나누는 이유는?**
> 차원이 커지면 내적의 분산이 d에 비례해 커져서 softmax가 한쪽으로 포화되고 기울기가 사라집니다. √d로 나눠 분산을 1 근처로 맞춥니다.

**Q. KV 캐시에 Q는 왜 없나요?**
> 새 토큰을 만들 때는 새 토큰의 Query와 과거 모든 토큰의 Key·Value만 필요합니다. 과거 토큰의 Query는 그 토큰을 만들 때
> 한 번 쓰이고 다시 쓰이지 않습니다. 반면 과거 K·V는 causal 마스크 때문에 이후에도 변하지 않으니 저장해서 재사용합니다.

**Q. GQA의 장점은?**
> 여러 Query 헤드가 하나의 KV 헤드를 공유해서 KV 캐시를 헤드 비율만큼 줄입니다. 디코드는 매 스텝 KV를 읽는 메모리 바운드
> 연산이라 용량과 TPOT이 함께 좋아지고, 품질 손실은 MQA보다 작습니다.
"""),
        md("### 답안"),
        solution(r'''
def my_attention(Q, K, V, causal=True):
    d = Q.shape[-1]
    s = Q @ K.T / np.sqrt(d)
    if causal:
        Tq, Tk = s.shape
        mask = np.triu(np.ones((Tq, Tk), dtype=bool), k=1 + (Tk - Tq))
        s = np.where(mask, -np.inf, s)
    return softmax(s) @ V


def my_gqa(x, Wq, Wk, Wv, n_q, n_kv):
    hd = Wq.shape[1] // n_q
    q, k, v = x @ Wq, x @ Wk, x @ Wv
    group = n_q // n_kv
    outs = []
    for h in range(n_q):
        g = h // group
        outs.append(my_attention(q[:, h*hd:(h+1)*hd], k[:, g*hd:(g+1)*hd], v[:, g*hd:(g+1)*hd]))
    return np.concatenate(outs, axis=1)


def my_param_count(hidden, layers, n_q, n_kv, head_dim, ffn, vocab, qkv_bias=True, tied=False):
    q_out, kv_out = n_q * head_dim, n_kv * head_dim
    attn = hidden * q_out + 2 * hidden * kv_out + q_out * hidden
    if qkv_bias:
        attn += q_out + 2 * kv_out
    per_layer = attn + 3 * hidden * ffn + 2 * hidden
    emb = vocab * hidden
    return layers * per_layer + emb + (0 if tied else emb) + hidden


def my_kv_bytes_per_token(layers, n_kv, head_dim, dtype_bytes=2):
    return 2 * layers * n_kv * head_dim * dtype_bytes
'''),
    ]
    return write("b07_attention_transformer.ipynb", "어텐션과 트랜스포머", cells)


# ---------------------------------------------------------------------------
def b08():
    cells = [
        md(r"""
# b08. 생성 과정과 KV 캐시 — 직접 만들어서 결과가 같은지 확인한다
""" + HEADER + day_plan(8, "약 2.5시간", [
            "1절: 자기회귀 생성, prefill과 decode의 차이 (그림을 직접 그리기)",
            "연습 1: 캐시 없이 매번 전체를 다시 계산하는 생성기",
            "연습 2: KV 캐시를 쓰는 생성기 — 결과가 '정확히' 같은지 검증 (오늘의 핵심)",
            "3절 + 연습 3: 캐시가 아끼는 연산량 세기",
            "4절: 지표 TTFT, TPOT, 처리량 — 이 프로젝트가 재는 것",
            "면접 질문 + '캐시가 있으면 왜 결과가 같나'를 1분 안에 설명하기",
        ]) + r"""
### 왜 이걸 하나

KV 캐시는 "속도를 위해 정확도를 포기하는" 근사가 아닙니다. **수학적으로 같은 결과를 더 적은 계산으로** 내는 장치입니다.
이걸 직접 확인하는 것이 오늘의 목표입니다. 그리고 그 대가가 **메모리**라는 것 — 이 프로젝트 전체의 출발점 — 을
숫자로 봅니다.

---

## 1. 생성은 반복이다

```
프롬프트: "대한민국의 수도는"  →  [모델]  →  "서울"
"대한민국의 수도는 서울"        →  [모델]  →  "입니다"
"대한민국의 수도는 서울입니다"  →  [모델]  →  "."   ...
```

두 단계로 나뉩니다.

| | Prefill | Decode |
|---|---|---|
| 입력 | 프롬프트 전체 (수백~수만 토큰) 한 번에 | 직전 토큰 1개 |
| 하는 일 | 모든 위치의 K, V를 계산해 캐시에 채움 + 첫 토큰 생성 | 새 토큰의 Q,K,V 계산, 캐시 전체를 읽어 어텐션, 캐시에 K,V 추가 |
| 행렬곱 모양 | GEMM (토큰 수 × hidden) | GEMV (1 × hidden) |
| 병목 | **연산** (b10) | **메모리 대역폭** — 매 스텝 가중치 전체 + KV 전체를 읽음 |
| 지표 | **TTFT** (첫 토큰까지 시간) | **TPOT** (토큰당 시간) |

**Prefix caching**(b12)은 prefill의 일부를 건너뛰는 것입니다. 이전 요청이 같은 앞부분을 이미 계산했다면 그 K, V를
가져다 쓰고 나머지만 계산합니다. → TTFT가 줄어듭니다. 이 프로젝트의 kvexp 실험이 잰 것이 바로 이것입니다.

## 2. 아주 작은 모델로 직접 해 보기

아래 셋업 셀에 **어텐션 1층짜리 장난감 언어 모델**이 있습니다(어휘 50, hidden 16). 구조는 진짜와 같습니다:
임베딩 + 위치 임베딩 → Q,K,V 투영 → causal 어텐션 → 출력 투영 + 잔차 → lm_head.
"""),
        setup(BOOTSTRAP),
        setup(r"""
import numpy as np
rng = np.random.default_rng(7)
VOCAB, D, MAXLEN = 50, 16, 64
E = rng.standard_normal((VOCAB, D)) * 0.5      # 토큰 임베딩
P = rng.standard_normal((MAXLEN, D)) * 0.5     # 위치 임베딩
Wq, Wk, Wv, Wo = (rng.standard_normal((D, D)) / np.sqrt(D) for _ in range(4))
U = rng.standard_normal((D, VOCAB))            # lm_head

def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

def embed(tokens, start_pos=0):
    tokens = np.asarray(tokens)
    return E[tokens] + P[start_pos:start_pos + len(tokens)]

def project(h):
    return h @ Wq, h @ Wk, h @ Wv

def attend(q, K, V):
    # q: (n, D) 새 위치들의 쿼리, K/V: (T, D) 0..T-1 위치. q의 마지막 행은 위치 T-1이라고 가정.
    n, T = q.shape[0], K.shape[0]
    s = q @ K.T / np.sqrt(D)
    mask = np.triu(np.ones((n, T), dtype=bool), k=1 + (T - n))
    s = np.where(mask, -np.inf, s)
    return softmax(s) @ V

def head(h, a):
    return (h + a @ Wo) @ U         # 잔차 + 출력 투영 -> 로짓
print("장난감 LM 준비 완료: 어휘", VOCAB, "hidden", D)
"""),
        md(r"""
### 연습 1 — 캐시 없는 생성기 `my_generate_nocache(prompt, n_new)`

매 스텝 **지금까지의 전체 토큰 열**을 `embed → project → attend → head` 에 통과시키고, 마지막 위치의 로짓에서
argmax(greedy)를 골라 붙입니다. 반환: (생성된 토큰 리스트, 각 스텝의 마지막 로짓 리스트)
"""),
        exercise(r'''
def my_generate_nocache(prompt, n_new):
    toks = list(prompt); out, logits_hist = [], []
    for _ in range(n_new):
        # TODO
        raise NotImplementedError
    return out, logits_hist
'''),
        md(r"""
### 연습 2 — KV 캐시 생성기 `my_generate_cached(prompt, n_new)`

1. **Prefill**: 프롬프트 전체로 K, V를 계산해 캐시에 저장하고, 마지막 위치 로짓으로 첫 토큰을 고릅니다.
2. **Decode**: 새 토큰 **하나만** `embed(..., start_pos=현재 길이)` → project → K, V를 캐시 뒤에 붙임 →
   그 토큰의 q 하나로 캐시 전체에 attend → head.

반환 형식은 연습 1과 같습니다. 그리고 `cache_bytes` 하나를 더 돌려주세요: 마지막 캐시의 K와 V의 바이트 합(`.nbytes`).
"""),
        exercise(r'''
def my_generate_cached(prompt, n_new):
    # TODO: prefill -> decode 루프. (out, logits_hist, cache_bytes) 반환
    raise NotImplementedError
'''),
        test(r'''
prompt = [3, 14, 15, 9, 26, 5]
a, la = my_generate_nocache(prompt, 12)
b, lb, nbytes = my_generate_cached(prompt, 12)
assert a == b, f"생성 결과가 달라요: {a} vs {b}"
for x, y in zip(la, lb):
    assert np.allclose(x, y, atol=1e-10), "로짓까지 같아야 합니다(부동소수 오차 범위)"
assert nbytes == 2 * (len(prompt) + 12 - 1) * D * 8, "K+V × 위치 수 × D × float64 8바이트"
print("연습 1·2 통과 — 캐시를 써도 결과는 정확히 같습니다:", b)
'''),
        md(r"""
## 3. 캐시가 아끼는 것, 그리고 대가

n_new개를 생성할 때 **K, V 투영을 몇 번 계산하나**(토큰-위치 단위)?

- 캐시 없음: 스텝 i에서 (프롬프트 + i)개 위치를 전부 다시 → `Σ_{i=0}^{n-1} (p + i)`
- 캐시 있음: prefill에서 p개, 이후 스텝마다 1개 → `p + (n - 1)`

### 연습 3 — `my_kv_projections(p, n, cached)`
"""),
        exercise(r'''
def my_kv_projections(p, n, cached):
    # TODO
    raise NotImplementedError
'''),
        test(r'''
assert my_kv_projections(6, 12, cached=False) == sum(6 + i for i in range(12))
assert my_kv_projections(6, 12, cached=True) == 17
r = my_kv_projections(8000, 500, False) / my_kv_projections(8000, 500, True)
assert r > 400
print(f"연습 3 통과 — 8K 프롬프트에서 500토큰 생성: 캐시가 투영 계산을 {r:.0f}배 줄입니다")
'''),
        md(r"""
**대가**: 그만큼의 K, V를 메모리에 들고 있어야 합니다. 진짜 모델에서는 토큰당 `2 × 레이어 × KV헤드 × head_dim × 2바이트`
— Qwen2.5-7B 56 KiB, Qwen3-8B 144 KiB. 8K 토큰 대화 하나가 0.4~1.1 GiB를 차지합니다. **계산을 메모리로 바꾼 것**이고,
그 메모리가 모자라는 것이 이 프로젝트의 주제입니다.

## 4. 지표 — 이 프로젝트가 재는 것

| 지표 | 정의 | 무엇이 결정하나 |
|---|---|---|
| **TTFT** (Time To First Token) | 요청 도착 → 첫 토큰 | 대기열 + prefill(캐시 미스 부분) + KV 복원 |
| **TPOT** (Time Per Output Token) / ITL | 이후 토큰 사이 간격 | 가중치+KV 읽기 시간(대역폭) + 런타임 오버헤드 |
| E2E 지연 | 전체 | TTFT + TPOT × (출력 토큰 - 1) |
| 처리량 | 초당 토큰 / 초당 요청 | 배치 크기, 스케줄링 |
| **SLO 충족률 / goodput** | TTFT와 TPOT 목표를 **둘 다** 지킨 요청 비율 | 위 전부 |

채팅 서비스는 TTFT(응답 시작이 빠른가)와 TPOT(읽는 속도보다 빠른가, 보통 50ms 이하면 충분)가 체감 품질입니다.

## 현업 메모

- HuggingFace에서는 `model(input_ids, past_key_values=cache, use_cache=True)`로 위의 연습 2를 합니다. 이 프로젝트의
  `kvtier/kvexp.py`가 그 캐시 객체를 블록 단위로 잘라 GPU/호스트/NVMe에 나눠 담는 실험입니다.
- 실제 서빙 엔진(vLLM, SGLang, TensorRT-LLM)은 이 캐시를 **블록(페이지) 단위**로 관리합니다(b09).
- 배치 디코드: 여러 사용자의 토큰 1개씩을 묶어 한 번에 계산하면 가중치를 한 번 읽어 여러 토큰에 씁니다.
  디코드 처리량을 올리는 가장 큰 수단이고, 그래서 **KV 용량 = 동시 사용자 수 = 처리량**이 됩니다.

## 면접에서 이걸 어떻게 쓰나

**Q. KV 캐시는 근사인가요?**
> 아닙니다. causal 어텐션에서 과거 토큰의 K·V는 이후 토큰에 의해 바뀌지 않으므로, 저장해 둔 값을 쓰는 것과 다시 계산하는 것은
> 수학적으로 같습니다. 저는 장난감 모델로 두 방식의 로짓이 부동소수 오차 범위에서 같음을 확인했습니다.

**Q. prefill과 decode는 어떻게 다른가요?**
> prefill은 프롬프트 전체를 한 번에 처리하는 행렬×행렬 연산이라 연산기가 병목이고 TTFT를 결정합니다. decode는 토큰 하나씩
> 처리하는 행렬×벡터 연산이라 매 스텝 가중치와 KV를 다 읽어야 해서 메모리 대역폭이 병목이고 TPOT을 결정합니다.
"""),
        md("### 답안"),
        solution(r'''
def my_generate_nocache(prompt, n_new):
    toks = list(prompt); out, logits_hist = [], []
    for _ in range(n_new):
        h = embed(toks)
        q, k, v = project(h)
        a = attend(q, k, v)
        logits = head(h, a)[-1]
        nxt = int(logits.argmax())
        logits_hist.append(logits); out.append(nxt); toks.append(nxt)
    return out, logits_hist


def my_generate_cached(prompt, n_new):
    h = embed(prompt)
    q, K, V = project(h)
    logits = head(h, attend(q, K, V))[-1]
    out, logits_hist = [int(logits.argmax())], [logits]
    for _ in range(n_new - 1):
        pos = K.shape[0]
        h1 = embed([out[-1]], start_pos=pos)
        q1, k1, v1 = project(h1)
        K = np.concatenate([K, k1]); V = np.concatenate([V, v1])
        logits = head(h1, attend(q1, K, V))[-1]
        out.append(int(logits.argmax())); logits_hist.append(logits)
    return out, logits_hist, K.nbytes + V.nbytes


def my_kv_projections(p, n, cached):
    if cached:
        return p + (n - 1)
    return sum(p + i for i in range(n))
'''),
    ]
    return write("b08_generation_kv_cache.ipynb", "생성과 KV 캐시", cells)
