"""Notebooks 01-04: KV 산수 / prefix 캐시 / roofline / trace 분석."""

from __future__ import annotations

from nbkit import BOOTSTRAP, HEADER, exercise, md, setup, solution, test, write


def nb01():
    cells = [
        md(r"""
# 01. KV 캐시는 몇 바이트인가

""" + HEADER + r"""
### 이 노트북을 왜 만들었나

이 프로젝트의 모든 결론은 **"토큰 하나의 KV가 몇 바이트인가"** 라는 단 하나의 숫자에서 출발합니다.
이 숫자를 모르면 "GPU 24GB에 몇 명을 동시에 받을 수 있나", "캐시를 얼마나 둬야 하나" 같은 질문에
답할 수 없습니다. 그래서 저장소에서 가장 먼저 만든 파일이 `kvtier/kvcalc.py`이고,
보고서·그림·포트폴리오의 모든 수치가 이 파일 하나에서 나옵니다.

면접에서 이 계산은 거의 반드시 나옵니다. 종이에 손으로 쓸 수 있어야 합니다.

### 0에서 시작하는 설명

언어 모델은 글을 **토큰**(대략 단어 조각) 단위로 읽습니다. 한 토큰을 읽을 때마다 모델은 그 토큰에 대한
두 종류의 벡터를 만듭니다. 이름이 **Key**와 **Value**입니다. (왜 두 개인지는 지금 몰라도 됩니다.
"어텐션"이라는 계산에 그 두 개가 필요합니다.)

중요한 성질 하나: 다음 토큰을 만들 때 **앞에 나온 모든 토큰의 K와 V가 다시 필요합니다.**
매번 다시 계산하면 느리니까 메모리에 쌓아둡니다. 그 쌓아둔 것이 **KV 캐시**입니다.

그럼 한 토큰이 차지하는 바이트는:

```
KV bytes/token = 2  ×  레이어 수  ×  KV 헤드 수  ×  헤드 차원  ×  숫자 하나의 바이트
                 │        │             │            │              │
              K와 V     층마다       헤드 개수     헤드 하나의     bf16 = 2바이트
              두 개     따로 저장     (GQA)        벡터 길이      fp8  = 1바이트
```

Qwen3-8B의 실제 값(레이어 36, KV 헤드 8, 헤드 차원 128, bf16)을 넣어 보면:

```
2 × 36 × 8 × 128 × 2 = 147,456 바이트 = 144 KiB
```

토큰 하나가 **144 KiB**. 8,000토큰짜리 긴 프롬프트 하나면 1.125 GiB입니다. 사람 10명이면 11 GiB.
24GB 그래픽카드가 금방 차는 이유가 이것입니다.

### GQA가 뭔지 (여기서 공짜로 4배 절약됩니다)

원래 어텐션은 Query 헤드 개수만큼 Key/Value 헤드도 필요했습니다(MHA). Qwen3-8B는 Query 헤드가 32개인데
KV 헤드는 8개뿐입니다. 4개의 Query가 1개의 KV를 공유합니다. 이것이 **GQA(Grouped Query Attention)** 이고,
덕분에 KV 캐시가 **4배** 작습니다. 공식에 `kv_heads`가 들어가는 이유입니다.
"""),
        setup(BOOTSTRAP),
        setup("""
from kvtier.kvcalc import MODELS, GPUS, GiB, KiB, fmt_bytes, kv_capacity_after_weights
m = MODELS["qwen3-8b"]
print(m)
print("정답지(라이브러리):", m.kv_bytes_per_token("bf16"), "바이트/토큰")
"""),
        md(r"""
### 연습 1 — 공식을 함수로

아래 `my_kv_bytes_per_token`을 채우세요. `dtype_bytes`는 bf16이면 2, fp8이면 1입니다.
그리고 `my_tokens_in_capacity`는 "용량(바이트)이 주어지면 몇 토큰이 들어가나"를 구합니다.
(남는 공간에 토큰을 반 개 넣을 수는 없으니 **내림**입니다. `//` 를 쓰세요.)
"""),
        exercise('''
def my_kv_bytes_per_token(layers, kv_heads, head_dim, dtype_bytes):
    """한 토큰의 KV 바이트 수."""
    # TODO: 한 줄입니다. 위의 공식을 그대로 옮기세요.
    raise NotImplementedError


def my_tokens_in_capacity(capacity_bytes, bytes_per_token):
    """capacity_bytes 안에 들어가는 토큰 수 (내림)."""
    # TODO
    raise NotImplementedError


def my_gqa_saving(q_heads, kv_heads):
    """GQA가 MHA 대비 KV를 몇 배 줄이는가."""
    # TODO
    raise NotImplementedError
'''),
        test('''
# 채점
assert my_kv_bytes_per_token(36, 8, 128, 2) == 147456
assert my_kv_bytes_per_token(36, 8, 128, 1) == 73728, "fp8이면 정확히 절반"
assert my_kv_bytes_per_token(16, 8, 64, 2) == 32768, "Llama-3.2-1B"
assert my_tokens_in_capacity(7_328_219_473, 147456) == 49697
assert my_tokens_in_capacity(1000, 147456) == 0, "한 토큰도 못 들어가면 0"
assert my_gqa_saving(32, 8) == 4

# 라이브러리와 교차 검증 — 두 구현이 같은 답을 내야 한다
for key, mm in MODELS.items():
    mine = my_kv_bytes_per_token(mm.layers, mm.kv_heads, mm.head_dim, 2)
    assert mine == mm.kv_bytes_per_token("bf16"), key
print("연습 1 통과")
'''),
        md(r"""
### 연습 2 — 이 GPU에 몇 명 태울 수 있나

실제로 서버를 띄우면 24GB가 전부 KV 캐시가 되지 않습니다. 순서가 이렇습니다.

1. **가중치**(모델 파라미터)를 먼저 올린다 → Qwen3-8B bf16 = 8.19e9 × 2바이트 = 15.26 GiB
2. 활성값·CUDA 그래프·단편화 같은 **부대 비용**을 뺀다 (여기서는 8%로 가정)
3. **남은 것**이 KV 캐시 공간

그리고 "요청 하나"가 쓰는 KV는 `(입력 토큰 + 생성 토큰) × bytes/token`입니다.
"""),
        exercise('''
def my_kv_room(vram_bytes, weight_bytes, overhead_frac=0.08):
    """KV에 쓸 수 있는 바이트. 음수가 되면 0."""
    # TODO: vram에서 부대비용 비율을 뺀 뒤 가중치를 빼세요. max(0, ...) 처리도.
    raise NotImplementedError


def my_concurrent_requests(vram_bytes, weight_bytes, bytes_per_token,
                           input_len, output_len, overhead_frac=0.08):
    """같은 길이의 요청을 동시에 몇 개 받을 수 있나 (내림)."""
    # TODO
    raise NotImplementedError
'''),
        test('''
gpu = GPUS["rtx3090ti"]
w = m.weight_bytes("bf16")
room = my_kv_room(gpu.vram_bytes, w)
assert abs(room - kv_capacity_after_weights(gpu, m)) < 1
assert my_kv_room(16 * GiB, 60 * GiB) == 0, "안 들어가면 0"

n = my_concurrent_requests(gpu.vram_bytes, w, m.kv_bytes_per_token(), 8000, 1000)
assert n == 5, f"8K 입력 + 1K 생성이면 5개가 한계인데 {n}이 나왔습니다"
n_fp8 = my_concurrent_requests(gpu.vram_bytes, w, m.kv_bytes_per_token("fp8"), 8000, 1000)
assert n_fp8 == 2 * n + 1 or n_fp8 >= 2 * n, "KV를 fp8로 바꾸면 거의 2배"
print(f"연습 2 통과 — 3090 Ti + Qwen3-8B는 9K 토큰 요청 {n}개가 동시 한계")
'''),
        md(r"""
### 왜 이 숫자가 중요한가

- 동시 5개. 즉 이 장비는 **처리량 기계가 아니라 지연시간 실험 장비**입니다.
  이 프로젝트가 "용량 압박"을 주제로 삼은 이유가 여기 있습니다.
- Mooncake trace의 입력 p50은 7,884토큰입니다. 즉 **실제 트래픽의 중간값 요청 하나가 1.1 GiB**를 씁니다.
- fp8로 KV를 반으로 줄이면 수용량이 2배가 됩니다. 그래서 KV 양자화는 "품질 문제"가 아니라
  "용량 문제"로 먼저 논의됩니다.

### 힌트

- `my_kv_bytes_per_token`: `2 * layers * kv_heads * head_dim * dtype_bytes`
- `my_kv_room`: `max(0.0, vram_bytes * (1 - overhead_frac) - weight_bytes)`
- `my_concurrent_requests`: 요청 하나의 KV 바이트를 먼저 구하고 `my_kv_room(...) // 그 값`
"""),
        md("### 답안"),
        solution('''
def my_kv_bytes_per_token(layers, kv_heads, head_dim, dtype_bytes):
    return 2 * layers * kv_heads * head_dim * dtype_bytes


def my_tokens_in_capacity(capacity_bytes, bytes_per_token):
    return int(capacity_bytes // bytes_per_token)


def my_gqa_saving(q_heads, kv_heads):
    return q_heads / kv_heads


def my_kv_room(vram_bytes, weight_bytes, overhead_frac=0.08):
    return max(0.0, vram_bytes * (1 - overhead_frac) - weight_bytes)


def my_concurrent_requests(vram_bytes, weight_bytes, bytes_per_token,
                           input_len, output_len, overhead_frac=0.08):
    per_request = (input_len + output_len) * bytes_per_token
    return int(my_kv_room(vram_bytes, weight_bytes, overhead_frac) // per_request)
'''),
        md(r"""
""" + "## 면접에서 이걸 어떻게 쓰나" + r"""

**Q. KV 캐시 크기 공식을 써 보세요.**
> 2 × 레이어 × KV헤드 × 헤드차원 × 원소바이트 × 토큰 수입니다. 2는 K와 V, KV헤드는 GQA 때문에
> Query 헤드보다 작습니다. Qwen3-8B bf16이면 토큰당 144 KiB이고, 8K 프롬프트 하나가 1.125 GiB입니다.

**Q. GQA는 왜 쓰나요?**
> KV 캐시가 Query 헤드 수가 아니라 KV 헤드 수에 비례하기 때문입니다. Qwen3-8B는 32:8이라 4배 절약됩니다.
> 디코드가 메모리 바운드라서, KV가 작아지면 용량뿐 아니라 매 스텝 읽는 바이트도 줄어 TPOT도 좋아집니다.

**Q. 24GB 카드에 8B 모델을 올리면 동시 몇 명을 받습니까?**
> 가중치 15.3 GiB를 빼고 부대비용 8%를 가정하면 KV에 6.8 GiB, 약 5만 토큰입니다.
> 9K 토큰짜리 요청이면 5개가 한계입니다. 그래서 이 장비는 처리량보다 용량 제약 실험에 적합합니다.
"""),
    ]
    return write("01_kv_cache_math.ipynb", "KV 캐시 바이트 계산", cells)


def nb02():
    cells = [
        md(r"""
# 02. Prefix 캐시 — 앞부분이 같으면 계산을 건너뛴다

""" + HEADER + r"""
### 이 노트북을 왜 만들었나

같은 시스템 프롬프트로 시작하는 요청, 같은 대화의 두 번째 턴, 같은 도구 설명을 붙인 에이전트 호출.
이들은 **앞부분(prefix)이 완전히 같습니다.** 앞부분의 KV를 이미 갖고 있다면 그만큼 계산을 건너뛸 수 있고,
그게 TTFT(첫 토큰까지 걸리는 시간)를 몇 배 줄입니다.

그런데 실제 엔진(vLLM, SGLang)에는 사람들이 자주 틀리는 **두 가지 규칙**이 있습니다.
저는 이 두 규칙을 `kvtier/sim.py`에 구현하고 테스트로 못박았습니다. 이 노트북에서 직접 구현해 봅니다.

### 규칙 1. 재사용은 "접두사 연속"이다

블록 단위로 생각합시다. Mooncake trace는 512토큰마다 해시 하나를 줍니다. 요청이 블록
`[A, B, C, D]`를 쓰는데 캐시에 `A`와 `C`, `D`가 있고 `B`가 없다면?

**A만 재사용됩니다.** B를 계산해야 하는 순간, C와 D의 KV는 "B가 다른 값일 때 계산된 것"이므로
쓸 수 없습니다. 어텐션은 앞의 모든 토큰에 의존하니까요.

> 이 성질이 이 프로젝트의 차별점으로 이어집니다. **블록 0을 버리면 그 뒤 전부가 쓸모없어집니다.**
> LRU는 이걸 모릅니다. 그래서 `reuse-value` 정책(얕은 블록을 끝까지 지키기)을 만들었습니다.

### 규칙 2. 재사용은 블록 단위다

블록 크기가 512인데 프롬프트가 700토큰이면, 재사용 가능한 건 앞의 1블록(512토큰)뿐입니다.
나머지 188토큰은 블록이 꽉 차지 않아 캐시에 올라가지 않습니다. 블록 크기가 작으면 재사용 입도가
세밀해지지만 관리 비용과 전송 효율이 나빠집니다(vLLM이 전송 블록을 0.5~2 MB로 키운 이유).
"""),
        setup(BOOTSTRAP),
        setup("""
from kvtier import sim
from kvtier.traces import Request, Trace, synthetic_agents

# 블록 4개를 쓰는 요청 두 개. 두 번째는 B가 다르다.
demo_trace = Trace("demo", [
    Request(ts_ms=0, input_len=4 * 512, output_len=10, hash_ids=(1, 2, 3, 4)),
    Request(ts_ms=1, input_len=4 * 512, output_len=10, hash_ids=(1, 99, 3, 4)),
], block_size=512)
print(sim.simulate(demo_trace, 10**9, "infinite").as_row())
"""),
        md(r"""
위 결과에서 `l1_hit_blocks`가 **1**입니다. 두 번째 요청은 블록 1만 재사용했습니다.
3과 4가 캐시에 있었는데도요. 규칙 1이 이것입니다.

### 연습 1 — 히트 세기

캐시를 그냥 `set`으로 두고, 요청의 블록 목록에서 **앞에서부터 연속으로** 캐시에 있는 개수를 세세요.
"""),
        exercise('''
def count_prefix_hits(cached_blocks, request_blocks):
    """앞에서부터 연속으로 캐시에 있는 블록 수.

    count_prefix_hits({1,3,4}, [1,2,3,4]) == 1   # 2에서 끊긴다
    count_prefix_hits({1,2,3}, [1,2,3])   == 3
    count_prefix_hits({2,3},   [1,2,3])   == 0   # 첫 블록부터 미스
    """
    # TODO: for 루프를 돌면서 없으면 break
    raise NotImplementedError


def full_blocks(input_len, block_size):
    """프롬프트에서 재사용 대상이 되는 '꽉 찬 블록' 수."""
    # TODO
    raise NotImplementedError
'''),
        test('''
assert count_prefix_hits({1, 3, 4}, [1, 2, 3, 4]) == 1
assert count_prefix_hits({1, 2, 3}, [1, 2, 3]) == 3
assert count_prefix_hits({2, 3}, [1, 2, 3]) == 0
assert count_prefix_hits(set(), []) == 0
assert full_blocks(700, 512) == 1 and full_blocks(1024, 512) == 2 and full_blocks(511, 512) == 0
print("연습 1 통과")
'''),
        md(r"""
### 연습 2 — LRU 캐시를 직접

용량이 유한하면 무언가를 버려야 합니다. 가장 흔한 정책이 **LRU(Least Recently Used)**:
"가장 오래 안 쓴 것부터 버린다".

파이썬에서는 `collections.OrderedDict`로 세 줄에 끝납니다.
- 쓸 때마다 `move_to_end(key)` → 최근 쓴 것이 뒤로 간다
- 꽉 찼으면 `popitem(last=False)` → 앞(가장 오래된 것)을 버린다

이제 **요청들을 순서대로 흘려보내며 전체 hit rate를 구하는** 시뮬레이터를 만듭니다.
"""),
        exercise('''
from collections import OrderedDict

class MyLRU:
    def __init__(self, capacity):
        self.capacity = capacity
        self.store = OrderedDict()
        self.evictions = 0

    def __contains__(self, key):
        return key in self.store

    def touch(self, key):
        # TODO: 이미 있는 블록을 '최근 사용'으로 올린다
        raise NotImplementedError

    def insert(self, key):
        # TODO: 없으면 넣는다. 꽉 찼으면 가장 오래된 것부터 버리고(self.evictions 증가) 넣는다.
        raise NotImplementedError


def my_simulate(trace, capacity):
    """반환: (hit_blocks, query_blocks). hit_rate = hit/query."""
    cache = MyLRU(capacity)
    hits = queries = 0
    for req in trace.requests:
        blocks = list(req.hash_ids[:full_blocks(req.input_len, trace.block_size)])
        queries += len(blocks)
        # TODO:
        #  1) 앞에서부터 연속 히트를 센다 (히트한 블록은 touch)
        #  2) 첫 미스 이후의 블록은 '계산한 결과'로서 캐시에 insert 한다
        #     (주의: 히트한 블록도 touch 로 최신화해야 한다)
        raise NotImplementedError
    return hits, queries
'''),
        test('''
tr = synthetic_agents(n_agents=4, turns=6, shared_prefix_blocks=3, seed=0)

# 무한 용량이면 라이브러리와 같은 답이 나와야 한다
h, q = my_simulate(tr, 10**9)
ref = sim.simulate(tr, 10**9, "infinite")
assert (h, q) == (ref.l1_hit_blocks, ref.query_blocks), (h, q, ref.as_row())

# 용량이 작아지면 hit rate가 떨어진다 (단조성)
rates = []
for cap in (2, 4, 8, 16, 64, 10**9):
    h, q = my_simulate(tr, cap)
    rates.append(h / q)
assert rates == sorted(rates), rates

# LRU 라이브러리 구현과도 일치해야 한다
for cap in (4, 16, 64):
    h, q = my_simulate(tr, cap)
    r = sim.simulate(tr, cap, "lru")
    assert abs(h / q - r.hit_rate) < 1e-9, (cap, h / q, r.hit_rate)
print(f"연습 2 통과 — 용량별 hit rate: {[round(x, 3) for x in rates]}")
'''),
        md(r"""
### 연습 3 (핵심) — 얕은 블록을 지키는 정책

이제 이 프로젝트의 아이디어를 구현합니다. 축출할 때 **prefix 깊이(depth)** 를 봅니다.
깊이 0은 맨 앞 블록(시스템 프롬프트), 깊이 10은 대화 한참 뒤입니다.

규칙 1 때문에 **얕은 블록이 더 가치 있습니다.** 얕은 걸 버리면 뒤가 전부 무용지물이 되니까요.

```
rank = min(depth, 15) - min(freq-1, 3)      # 클수록 먼저 버린다
```
`freq`는 그 블록이 재사용된 횟수입니다. 자주 쓰인 블록은 rank를 깎아 보호합니다.
같은 rank 안에서는 LRU로 버립니다.
"""),
        exercise('''
def my_rank(depth, freq):
    """축출 우선순위. 0~15, 클수록 먼저 버린다."""
    # TODO: 위 식을 그대로. 0~15 범위로 잘라주세요(max/min).
    raise NotImplementedError
'''),
        test('''
assert my_rank(0, 1) == 0, "맨 앞 블록은 절대 먼저 버리지 않는다"
assert my_rank(15, 1) == 15
assert my_rank(20, 1) == 15, "15로 포화"
assert my_rank(5, 10) == 2, "자주 쓰이면 3까지 깎인다"
assert my_rank(1, 10) == 0, "음수가 되지 않는다"

# 라이브러리 구현과 비교
c = sim.PrefixCache(10, "reuse-value")
for d in range(0, 18):
    for f in (1, 2, 5, 9):
        assert my_rank(d, f) == c._rank(d, f), (d, f)

# 실제 효과: 용량이 모자랄 때 reuse-value가 LRU를 앞선다
tr2 = synthetic_agents(n_agents=16, turns=20, shared_prefix_blocks=6, seed=3)
lru = sim.simulate(tr2, 8, "lru").hit_rate
rv = sim.simulate(tr2, 8, "reuse-value").hit_rate
assert rv > lru, (lru, rv)
print(f"연습 3 통과 — 8블록 용량에서 LRU {lru*100:.1f}% vs reuse-value {rv*100:.1f}%")
'''),
        md(r"""
### 힌트

- `count_prefix_hits`: `for b in request_blocks: if b not in cached_blocks: break; n += 1`
- `MyLRU.insert`: `while len(self.store) >= self.capacity: self.store.popitem(last=False); self.evictions += 1`
- `my_simulate`의 핵심은 **"미스가 한 번 나오면 그 뒤는 전부 미스"** 라는 플래그 하나입니다.
- `my_rank`: `max(0, min(15, min(depth, 15) - min(freq - 1, 3)))`
"""),
        md("### 답안"),
        solution('''
def count_prefix_hits(cached_blocks, request_blocks):
    n = 0
    for b in request_blocks:
        if b not in cached_blocks:
            break
        n += 1
    return n


def full_blocks(input_len, block_size):
    return input_len // block_size


from collections import OrderedDict


class MyLRU:
    def __init__(self, capacity):
        self.capacity = capacity
        self.store = OrderedDict()
        self.evictions = 0

    def __contains__(self, key):
        return key in self.store

    def touch(self, key):
        if key in self.store:
            self.store.move_to_end(key)

    def insert(self, key):
        if key in self.store:
            self.store.move_to_end(key)
            return
        while len(self.store) >= self.capacity:
            self.store.popitem(last=False)
            self.evictions += 1
        self.store[key] = None


def my_simulate(trace, capacity):
    cache = MyLRU(capacity)
    hits = queries = 0
    for req in trace.requests:
        blocks = list(req.hash_ids[:full_blocks(req.input_len, trace.block_size)])
        queries += len(blocks)
        missed = False
        for b in blocks:
            if not missed and b in cache:
                cache.touch(b)
                hits += 1
            else:
                missed = True          # 규칙 1: 한 번 끊기면 뒤는 전부 미스
                cache.insert(b)
    return hits, queries


def my_rank(depth, freq):
    return max(0, min(15, min(depth, 15) - min(freq - 1, 3)))
'''),
        md(r"""
## 면접에서 이걸 어떻게 쓰나

**Q. prefix caching이 왜 효과가 큽니까?**
> prefill은 토큰 수에 비례(사실상 그 이상)해서 연산이 늘지만, 캐시된 KV를 재사용하면 그 연산이 0이 됩니다.
> Qwen3-8B/3090 Ti 기준 8K 프리픽스 재계산은 수 초인데, 그 KV를 PCIe로 복원하면 수십 ms입니다.

**Q. vLLM의 prefix caching과 SGLang의 RadixAttention 차이는?**
> vLLM은 블록 해시 체인으로 "완전 블록" 단위 재사용을, SGLang은 radix tree로 토큰 prefix를 관리하고
> LRU로 축출합니다. 공통점은 둘 다 접두사 연속이라는 점이고, 블록 크기가 재사용 입도와 단편화를
> 동시에 결정합니다.

**Q. 캐시 축출 정책을 개선할 여지가 있나요?**
> 있습니다. 재사용이 접두사 연속이라 **블록의 prefix 깊이가 가치에 직접 들어갑니다.** 얕은 블록을 버리면
> 뒤쪽 블록이 전부 고립됩니다. 제가 구현한 reuse-value는 깊이와 재사용 횟수로 rank를 매기고 같은 rank 안에서
> LRU로 버립니다. 용량이 빡빡한 구간에서 실제 trace 기준 LRU보다 +7.3pp, 멀티에이전트 합성 워크로드에서
> +29.7pp 높은 hit rate가 나왔습니다. 용량이 충분해지면 차이는 사라집니다 — 정책은 용량이 부족할 때만
> 의미가 있다는 게 결론입니다.
"""),
    ]
    return write("02_prefix_cache_sim.ipynb", "Prefix 캐시 시뮬레이터", cells)


def nb03():
    cells = [
        md(r"""
# 03. Prefill과 Decode, 그리고 Roofline

""" + HEADER + r"""
### 이 노트북을 왜 만들었나

"왜 메모리 회사가 AI 추론 성능을 좌우하나"에 대한 답이 이 노트북에 있습니다.
LLM 추론은 성격이 완전히 다른 두 단계로 나뉘고, 그중 하나는 **연산이 아니라 메모리 대역폭이**
성능 한계를 정합니다. 이걸 설명하지 못하면 메모리 회사 면접에서 할 말이 없습니다.

저는 이 모델을 `kvtier/tier.py`에 구현해서, 캐시 히트 수를 TTFT·TPOT로 환산하는 데 씁니다.

### 두 단계

| | Prefill (첫 토큰까지) | Decode (그 다음 토큰들) |
|---|---|---|
| 하는 일 | 입력 전체를 한 번에 처리 | 토큰 하나씩 생성 |
| 행렬 연산 | GEMM (행렬×행렬) | GEMV (행렬×벡터) |
| 병목 | **연산(compute-bound)** | **메모리 대역폭(memory-bound)** |
| 지표 | TTFT | TPOT (토큰당 시간) |

### 왜 decode가 메모리 바운드인가

토큰 하나를 만들려면 **모델 가중치 전부**(8B 모델이면 bf16으로 15.3 GiB)와
**지금까지의 KV 전부**를 메모리에서 읽어야 합니다. 그런데 연산량은 토큰 1개분뿐입니다.

```
읽는 바이트  : 15.3 GiB   (+ KV)
하는 연산    : 2 × 8.19e9 = 1.6e10 FLOP   (토큰 1개)
비율         : 약 1 FLOP / byte
```

3090 Ti는 1초에 1,008 GB를 읽고 80조 FLOP을 합니다. 즉 **1 바이트당 79 FLOP**을 할 수 있는 기계인데,
우리는 1 FLOP만 시킵니다. 연산기는 79분의 1만 일하고 나머지 시간은 메모리를 기다립니다.

그래서 TPOT 하한은 단순한 나눗셈입니다.

```
TPOT ≥ (가중치 바이트 + KV 바이트) / 메모리 대역폭
     = 15.3 GiB / 1008 GB/s ≈ 16 ms   (효율 80% 가정하면 20 ms)
```

**대역폭을 2배로 늘리면 TPOT이 절반이 됩니다.** HBM 세대 경쟁이 추론 속도 경쟁인 이유입니다.

### Roofline — 한 장의 그림으로

```
성능 = min( 연산 최대치 ,  (FLOP/byte) × 메모리 대역폭 )

      성능 ▲
           │          ┌──────────── 연산 한계 (80 TFLOPS)
           │        ／
           │      ／  ← 대역폭 한계 (기울기 = 1008 GB/s)
           │    ／
           └──／─────────────────────►  FLOP/byte
              ▲
          능선점 = 80e12 / 1008e9 ≈ 79 FLOP/byte
       decode는 여기(약 1)   prefill은 저 오른쪽
```
"""),
        setup(BOOTSTRAP),
        setup("""
from kvtier.kvcalc import MODELS, GPUS, GiB
from kvtier import tier
m, g = MODELS["qwen3-8b"], GPUS["rtx3090ti"]
print(f"{g.name}: BW {g.hbm_bw/1e9:.0f} GB/s, 연산 {g.dense_fp16_flops/1e12:.0f} TFLOPS, "
      f"능선점 {g.ridge_point():.0f} FLOP/B")
print("라이브러리 TPOT 하한:", round(tier.tpot_ms(m, g, 0), 2), "ms")
"""),
        md(r"""
### 연습 1 — TPOT 하한

`bw_eff`는 "실제로 쓸 수 있는 대역폭 비율"입니다(0.8 = 80%). 이론 최대치는 아무도 못 냅니다.
"""),
        exercise('''
def my_tpot_ms(weight_bytes, kv_bytes, bw_bytes_per_s, bw_eff=0.80):
    """토큰 하나를 만드는 데 걸리는 최소 시간(ms)."""
    # TODO: 읽어야 하는 총 바이트 / (대역폭 × 효율) → 초 → ms
    raise NotImplementedError


def my_tokens_per_second(tpot_ms):
    # TODO
    raise NotImplementedError


def my_arithmetic_intensity(flops, bytes_read):
    """FLOP per byte."""
    # TODO
    raise NotImplementedError


def my_ridge_point(peak_flops, bw_bytes_per_s):
    """이 기계의 능선점 (FLOP/byte)."""
    # TODO
    raise NotImplementedError
'''),
        test('''
w = m.weight_bytes("bf16")
t = my_tpot_ms(w, 0, g.hbm_bw)
assert abs(t - tier.tpot_ms(m, g, 0)) < 1e-6
assert 19 < t < 22, t
assert abs(my_tokens_per_second(20.0) - 50) < 1e-9

# KV가 쌓이면 느려진다
t8k = my_tpot_ms(w, m.kv_bytes(8192), g.hbm_bw)
assert t8k > t
assert my_tpot_ms(w, m.kv_bytes(8192, "fp8"), g.hbm_bw) < t8k, "fp8 KV는 읽는 양도 절반"

# 배치 1 디코드는 1 FLOP/byte 수준
ai = my_arithmetic_intensity(2 * m.params, w)
assert 0.5 < ai < 2, ai
ridge = my_ridge_point(g.dense_fp16_flops, g.hbm_bw)
assert abs(ridge - g.ridge_point()) < 1e-9 and ai < ridge / 10
print(f"연습 1 통과 — TPOT 하한 {t:.1f} ms ({my_tokens_per_second(t):.0f} tok/s), "
      f"intensity {ai:.1f} vs 능선점 {ridge:.0f} FLOP/B → 완전히 메모리 바운드")
'''),
        md(r"""
### 연습 2 — Prefill 시간과 손익분기

prefill 연산량은 두 항의 합입니다.

```
FLOPs ≈ 2 × 파라미터수 × 토큰수        (행렬 곱)
      + 2 × 레이어 × 토큰수² × hidden   (어텐션: 토큰끼리 다 비교하니 제곱)
```

두 번째 항 때문에 **프롬프트가 길어지면 재계산 비용이 제곱으로 늘어납니다.**
반면 캐시에서 KV를 복원하는 비용은 길이에 **비례**할 뿐입니다. 이 차이가 offloading의 근거입니다.
"""),
        exercise('''
def my_prefill_flops(params, layers, hidden, tokens):
    # TODO: 위 두 항의 합
    raise NotImplementedError


def my_prefill_ms(params, layers, hidden, tokens, peak_flops, flops_eff=0.35):
    # TODO: FLOPs / (peak × eff) → ms
    raise NotImplementedError


def my_restore_ms(tokens, bytes_per_token, link_bw, fixed_ms=0.3):
    """다른 계층에서 KV를 가져오는 시간(ms). 고정 비용 + 전송 시간."""
    # TODO
    raise NotImplementedError
'''),
        test('''
f = my_prefill_flops(m.params, m.layers, m.hidden, 8192)
assert abs(f - m.prefill_flops(8192)) < 1e-3
p = my_prefill_ms(m.params, m.layers, m.hidden, 8192, g.dense_fp16_flops)
assert abs(p - tier.prefill_ms(m, g, 8192)) < 1e-6

r = my_restore_ms(8192, m.kv_bytes_per_token(), 25e9)
assert p > 20 * r, f"재계산 {p:.0f}ms vs 복원 {r:.0f}ms — 복원이 압도적으로 싸야 한다"

# 제곱항 확인: 토큰을 2배로 하면 시간은 2배보다 더 늘어난다
assert my_prefill_ms(m.params, m.layers, m.hidden, 16384, g.dense_fp16_flops) > 2 * p
# 복원은 정확히 선형(고정비용 제외)
r2 = my_restore_ms(16384, m.kv_bytes_per_token(), 25e9)
assert abs((r2 - 0.3) - 2 * (r - 0.3)) < 1e-6
print(f"연습 2 통과 — 8K 재계산 {p:.0f} ms vs KV 복원 {r:.0f} ms ({p/r:.0f}배)")
'''),
        md(r"""
### 실제로 재 봤습니다 (RTX 3090 Ti)

이 노트북의 식이 맞는지 `kvtier calibrate`로 직접 측정했습니다.

| 항목 | 이 식의 예측 | 실측 |
|---|---|---|
| device read 대역폭 | 1,008 GB/s × 0.80 = 806 | **937 GB/s** (스펙의 93%) |
| dense FP16 GEMM | 80 TFLOPS | **80.6 TFLOPS** |
| TPOT 바이트 하한 | 20.3 ms | **17.4 ms** (측정 대역폭 반영) |
| 실제 TPOT (HF eager) | — | **113 ms** |

마지막 줄이 중요합니다. 바이트 하한은 17.4 ms인데 실제로는 113 ms가 나왔습니다. **6.5배 차이.**

이걸 "대역폭 효율이 15%네"라고 적으면 안 됩니다. 원인이 대역폭이 아니기 때문입니다.
HF transformers의 기본 실행 모드(eager)는 CUDA 그래프 없이 레이어마다 파이썬에서 커널을 띄웁니다.
그 호출 비용이 메모리를 읽는 시간보다 훨씬 큽니다. vLLM 같은 서빙 엔진이 CUDA 그래프와 퓨즈드 커널을
쓰는 이유가 바로 이것입니다.

> **교훈**: 측정값이 모델과 다를 때, 그 차이를 아무 파라미터에나 밀어 넣으면 숫자는 맞고 설명은 틀립니다.
> 그래서 이 프로젝트는 대역폭 항과 런타임 항을 분리했습니다(`Calibration.decode_overhead_ms`).

### 왜 이게 "메모리 회사의 기회"인가

1. **TPOT은 대역폭이 정한다** → HBM 세대가 토큰 생성 속도를 정한다.
2. **TTFT은 용량이 정한다** → KV를 담을 수 있으면 재계산이 사라진다. 담을 곳이 없으면 못 담는다.
3. **재계산은 제곱, 복원은 선형** → 프롬프트가 길어질수록 "느린 메모리라도 있는 게 낫다"가 된다.
   실제로 이 프로젝트의 계산에서는 DRAM·CXL 모두 **1토큰**만 재사용돼도 복원이 이득이고,
   NVMe조차 6토큰부터 이득입니다.

### 힌트

- `my_tpot_ms`: `(weight_bytes + kv_bytes) / (bw * bw_eff) * 1e3`
- `my_prefill_flops`: `2*params*tokens + 2*layers*tokens*tokens*hidden`
- `my_restore_ms`: `fixed_ms + tokens*bytes_per_token/link_bw*1e3`
"""),
        md("### 답안"),
        solution('''
def my_tpot_ms(weight_bytes, kv_bytes, bw_bytes_per_s, bw_eff=0.80):
    return (weight_bytes + kv_bytes) / (bw_bytes_per_s * bw_eff) * 1e3


def my_tokens_per_second(tpot_ms):
    return 1000.0 / tpot_ms


def my_arithmetic_intensity(flops, bytes_read):
    return flops / bytes_read


def my_ridge_point(peak_flops, bw_bytes_per_s):
    return peak_flops / bw_bytes_per_s


def my_prefill_flops(params, layers, hidden, tokens):
    return 2 * params * tokens + 2 * layers * tokens * tokens * hidden


def my_prefill_ms(params, layers, hidden, tokens, peak_flops, flops_eff=0.35):
    return my_prefill_flops(params, layers, hidden, tokens) / (peak_flops * flops_eff) * 1e3


def my_restore_ms(tokens, bytes_per_token, link_bw, fixed_ms=0.3):
    return fixed_ms + tokens * bytes_per_token / link_bw * 1e3
'''),
        md(r"""
## 면접에서 이걸 어떻게 쓰나

**Q. prefill과 decode의 차이를 설명하세요.**
> prefill은 입력 전체를 병렬로 처리하는 GEMM이라 compute-bound고, decode는 토큰마다 가중치와 KV를
> 전부 읽는 GEMV라 memory-bound입니다. 그래서 둘의 최적 자원이 다르고, Splitwise·DistServe처럼
> 두 단계를 분리해 서로 간섭하지 않게 하는 연구가 나왔습니다.

**Q. Roofline으로 설명해 보세요.**
> 성능은 min(연산 최대치, intensity × 대역폭)입니다. 3090 Ti의 능선점은 약 79 FLOP/byte인데
> 배치 1 디코드는 약 1 FLOP/byte입니다. 대역폭 선 위에 한참 왼쪽에 있으니, 연산기를 더 넣어도
> 아무 일도 안 일어납니다. 대역폭이나 읽는 바이트 수(양자화, GQA, KV 압축)를 건드려야 합니다.

**Q. 배치를 키우면 해결됩니까?**
> 가중치 읽기는 배치 전체가 나눠 쓰니 intensity가 올라갑니다. 하지만 KV 읽기는 배치에 비례해 같이
> 늘어나고, KV 용량도 비례해 늘어나 수용량 한계에 먼저 부딪힙니다. 결국 용량과 대역폭 둘 다
> 걸립니다 — 그게 제가 측정하려 한 것입니다.
"""),
    ]
    return write("03_roofline_prefill_decode.ipynb", "Prefill/Decode와 Roofline", cells)


def nb04():
    cells = [
        md(r"""
# 04. 실제 trace 읽기 — 숫자는 어디서 오는가

""" + HEADER + r"""
### 이 노트북을 왜 만들었나

"KV 캐시가 중요합니다"는 누구나 말합니다. **"실제 트래픽에서 33.8%가 재사용 가능하고,
그걸 다 담으려면 2.25 TiB가 필요하다"** 는 말은 데이터가 있어야 합니다.

그래서 `kvtier/traces.py`를 만들었습니다. Mooncake FAST'25 trace는 공개 trace 중 거의 유일하게
**prefix 공유 정보**(512토큰 블록 해시)를 담고 있습니다. Azure나 BurstGPT는 도착 시각과 토큰 수만 있어
"동시 KV 수요" 분석에는 좋지만 재사용 분석은 불가능합니다. 이 차이를 아는 것 자체가 실무 감각입니다.

### trace 한 줄은 이렇게 생겼습니다

```json
{"timestamp": 27482, "input_length": 6955, "output_length": 52,
 "hash_ids": [46, 47, 48, 49, 50, 51, ...]}
```

- `timestamp`: 요청이 도착한 시각(ms)
- `input_length` / `output_length`: 프롬프트 토큰 수 / 생성 토큰 수
- `hash_ids`: **512토큰 블록 단위 해시.** 두 요청이 앞의 12개 해시를 공유하면 6,144토큰 prefix를 공유합니다.

실제 대화 내용은 없습니다(개인정보). 하지만 **재사용 구조**는 그대로 들어있습니다.
우리가 필요한 건 그것뿐입니다.
"""),
        setup(BOOTSTRAP),
        setup("""
from kvtier import traces, sim
from kvtier.kvcalc import MODELS, GiB

m = MODELS["qwen3-8b"]
try:
    tr = traces.load(traces.fetch("mooncake-conversation"), limit=2000)
    tr.name = "mooncake-conversation"
except Exception as exc:
    print("다운로드 실패 → 합성 워크로드로 진행:", exc)
    tr = traces.synthetic_agents(n_agents=16, turns=24, shared_prefix_blocks=6)
print(tr.name, len(tr), "requests, block_size =", tr.block_size)
print(tr.stats())
"""),
        md(r"""
### 연습 1 — 재사용 상한 구하기

블록 참조가 전부 몇 번이고, 그중 **서로 다른** 블록은 몇 개인가. 이 비율이
"아무리 캐시가 커도 넘을 수 없는 재사용 상한"의 첫 근사치입니다.
"""),
        exercise('''
def my_reuse_fraction(trace):
    """블록 참조 중 '재방문'의 비율. (전체 참조 - 유니크) / 전체 참조"""
    # TODO: 모든 요청의 hash_ids를 모아 전체 개수와 집합 크기를 구하세요.
    raise NotImplementedError


def my_percentile(values, p):
    """정렬 후 p 퍼센타일 (0~100). 보간 없이 가장 가까운 원소."""
    # TODO
    raise NotImplementedError
'''),
        test('''
s = tr.stats()
assert abs(my_reuse_fraction(tr) - s["block_reuse_frac"]) < 1e-3  # stats()는 4자리 반올림
assert my_percentile([1, 2, 3, 4, 5], 50) == 3
assert my_percentile([1, 2, 3, 4, 5], 100) == 5
assert my_percentile([5], 99) == 5
inputs = [r.input_len for r in tr.requests]
assert my_percentile(inputs, 50) == s["input_p50"]
print(f"연습 1 통과 — {tr.name}: 재사용 참조 비율 {my_reuse_fraction(tr)*100:.1f}%, "
      f"입력 p50 {my_percentile(inputs, 50)} 토큰")
'''),
        md(r"""
### 연습 2 — 동시 KV 수요 (장비 선택의 근거)

"이 워크로드를 받으려면 메모리가 몇 GB 필요한가"를 계산합니다. 가정은 단순합니다.

- 요청이 도착하면 즉시 `input_len` 토큰의 KV를 점유한다
- 그 뒤 `tpot_ms`마다 1토큰씩 늘어나고, `output_len`개를 다 만들면 사라진다

이걸 시간축으로 샘플링하면 "시간별 KV 점유량" 곡선이 나옵니다. 이 곡선의 p99가
**거절 없이 받으려면 필요한 메모리**입니다.
"""),
        exercise('''
def my_kv_demand_at(trace, t_ms, bytes_per_token, tpot_ms=20.0):
    """시각 t_ms에 살아있는 모든 요청의 KV 바이트 합."""
    total_tokens = 0.0
    for r in trace.requests:
        # TODO:
        #  - 아직 도착 안 했으면 건너뛴다
        #  - 이미 끝났으면(도착 + output_len*tpot_ms < t_ms) 건너뛴다
        #  - 살아있으면 input_len + 지금까지 생성된 토큰 수(최대 output_len)를 더한다
        raise NotImplementedError
    return total_tokens * bytes_per_token
'''),
        test('''
bpt = m.kv_bytes_per_token()
t0 = tr.requests[0].ts_ms
assert my_kv_demand_at(tr, t0 - 10**9, bpt) == 0, "아무도 도착 안 한 시점은 0"

ref = sim.concurrent_kv_demand(tr, bpt, tpot_ms=20.0, sample_ms=5000)
i = len(ref) // 2
t_mid = t0 + int(ref[i][0] * 1000)
mine = my_kv_demand_at(tr, t_mid, bpt)
assert abs(mine - ref[i][1]) / max(1, ref[i][1]) < 0.02, (mine, ref[i][1])

peak = max(b for _, b in ref)
print(f"연습 2 통과 — 이 워크로드의 KV 수요 최대 {peak/GiB:.1f} GiB "
      f"(24 GiB 카드의 {peak/(24*GiB):.1f}배)")
'''),
        md(r"""
### 연습 3 — 용량-히트율 곡선의 무릎점

용량을 2배씩 늘려가며 hit rate를 재면 S자 곡선이 나옵니다. 어디까지 돈을 쓰면 되는지는
**무릎점**(무한 캐시 성능의 90%에 도달하는 최소 용량)으로 말합니다.
"""),
        exercise('''
def my_knee_blocks(trace, max_exp=15, target_frac=0.9):
    """무한 캐시 hit rate의 target_frac 배에 도달하는 최소 용량(블록 수). 없으면 None."""
    inf = sim.simulate(trace, 10**9, "infinite").hit_rate
    # TODO: 2^2, 2^3, ... 2^max_exp 용량에 대해 LRU로 돌려보고
    #       hit_rate >= inf * target_frac 인 첫 용량을 반환
    raise NotImplementedError
'''),
        test('''
k = my_knee_blocks(tr, max_exp=15)
inf = sim.simulate(tr, 10**9, "infinite").hit_rate
if k is None:
    print(f"무릎점이 2^15 블록({2**15 * m.block_bytes(tr.block_size)/GiB:.0f} GiB) 안에 없습니다 "
          f"— 그 자체가 결과입니다 (무한 캐시 상한 {inf*100:.1f}%)")
else:
    gib = k * m.block_bytes(tr.block_size) / GiB
    assert sim.simulate(tr, k, "lru").hit_rate >= inf * 0.9 - 1e-9
    assert k == 4 or sim.simulate(tr, k // 2, "lru").hit_rate < inf * 0.9, "최소 용량이어야 한다"
    print(f"연습 3 통과 — 무릎점 {k} 블록 = {gib:.0f} GiB (상한 {inf*100:.1f}%)")
'''),
        md(r"""
### 실제 측정 결과 (`results/EVAL.md`)

| trace | 요청 | 입력 p50 | 블록 재사용 | 무한캐시 hit | 무릎점 |
|---|---|---|---|---|---|
| mooncake-conversation | 4,000 | 7,884 | 32.6% | 33.8% | 32,768블록 = **2,304 GiB** |
| mooncake-toolagent | 4,000 | 6,367 | 49.4% | 52.1% | 16,384블록 = **1,152 GiB** |
| 합성 멀티에이전트 | 384 | 9,728 | 94.5% | 94.5% | 512블록 = 36 GiB |

읽는 법:
- 에이전트 워크로드가 대화형보다 **재사용이 훨씬 많습니다**(49% vs 33%). 도구 정의와 시스템 프롬프트를
  매 호출마다 다시 보내니까요.
- 무릎점이 TB 단위입니다. **단일 GPU로는 도달할 수 없고**, 그래서 "풀링된 2차 계층"이 등장합니다.
- 1시간 trace 샘플의 동시 KV 수요 p99는 약 90 GiB입니다. 24 GB 카드 한 장으로는 애초에 안 됩니다.

### 힌트

- `my_reuse_fraction`: `all_refs = [h for r in trace.requests for h in r.hash_ids]`
- `my_kv_demand_at`: `elapsed = t_ms - r.ts_ms`, 생성량은 `min(r.output_len, elapsed / tpot_ms)`
- `my_knee_blocks`: `for e in range(2, max_exp+1): cap = 2**e; ...`
"""),
        md("### 답안"),
        solution('''
def my_reuse_fraction(trace):
    refs = [h for r in trace.requests for h in r.hash_ids]
    if not refs:
        return 0.0
    return 1 - len(set(refs)) / len(refs)


def my_percentile(values, p):
    s = sorted(values)
    if not s:
        return 0
    k = min(len(s) - 1, int(round((p / 100) * (len(s) - 1))))
    return s[k]


def my_kv_demand_at(trace, t_ms, bytes_per_token, tpot_ms=20.0):
    total_tokens = 0.0
    for r in trace.requests:
        if r.ts_ms > t_ms:
            continue
        elapsed = t_ms - r.ts_ms
        if elapsed > r.output_len * tpot_ms:
            continue
        total_tokens += r.input_len + min(r.output_len, elapsed / tpot_ms)
    return total_tokens * bytes_per_token


def my_knee_blocks(trace, max_exp=15, target_frac=0.9):
    inf = sim.simulate(trace, 10**9, "infinite").hit_rate
    if inf <= 0:
        return None
    for e in range(2, max_exp + 1):
        cap = 2 ** e
        if sim.simulate(trace, cap, "lru").hit_rate >= inf * target_frac:
            return cap
    return None
'''),
        md(r"""
## 면접에서 이걸 어떻게 쓰나

**Q. 어떤 데이터로 검증했습니까?**
> Mooncake FAST'25 trace입니다. 공개 trace 중 512토큰 블록 해시로 prefix 공유 구조를 주는 거의 유일한
> 데이터여서 선택했습니다. Azure LLM Inference(2023/2024)와 BurstGPT는 도착 시각과 토큰 수만 있어
> 동시 KV 수요 분석에는 쓸 수 있지만 재사용률은 계산할 수 없습니다.

**Q. 1시간 샘플로 일반화할 수 있습니까?**
> 절대값은 못 합니다. 그래서 주장하는 건 곡선의 형태(무릎점의 존재와 위치 규모)와 워크로드 간 차이
> (에이전트 49% vs 대화 33%)입니다. 요청 길이는 단일 GPU 실측을 위해 `Trace.scaled()`로 축소했고,
> hash 구조는 1:1로 보존해 재사용 구조를 유지했습니다. 축소 비율은 보고서에 명시했습니다.

**Q. 이 분석이 메모리 제품 기획에 어떻게 쓰입니까?**
> 세 숫자가 직접 쓰입니다. (1) 동시 KV 수요 p99 → 필요 용량, (2) 무릎점 → 어느 계층에 얼마를 둘지,
> (3) 재사용 분포 → 계층 간 승격·강등 정책. 특히 무릎점이 TB 규모라는 건 노드 로컬 DRAM만으로는
> 부족하고 풀링(CXL)이 필요하다는 근거입니다.
"""),
    ]
    return write("04_trace_analysis.ipynb", "실제 trace 분석", cells)
