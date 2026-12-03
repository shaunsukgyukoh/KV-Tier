# KV-Tier

**실제 서비스 trace로 LLM KV 캐시의 용량·재사용·메모리 계층 민감도를 정량화한다.**
시뮬레이션은 GPU 없이 13초, 시간 모델은 RTX 3090 Ti 실측으로 보정했다.

> Trace-driven characterization of KV cache capacity, reuse, and memory-tier sensitivity for LLM serving.
> Qwen3-8B / RTX 3090 Ti / Mooncake FAST'25 traces.

```powershell
pip install -r requirements.txt
python -m kvtier.cli eval --calibrated   # 전체 평가 (13초, GPU 불필요) → results/ + figures/
python demo/run_demo.py --fast           # 면접관용 1분 데모
```

## 3분 요약

| 질문 | 값 |
|---|---|
| 토큰 하나의 KV는? | Qwen3-8B bf16 **144 KiB** (512토큰 블록 = 72 MiB) — **실측으로 검증됨** |
| 24 GB 카드가 담을 수 있는 KV는? | 가중치 15.26 GiB(실측 일치)를 뺀 **6.82 GiB = 49,697 토큰 = 97 블록** |
| 실제 트래픽의 재사용 가능 prefix는? | 대화형 **33.8%**, 에이전트형 **52.1%** (무한 캐시 상한) |
| 그걸 다 담으려면? | 무릎점(상한의 90%) **1.1 ~ 2.3 TiB** → 단일 GPU로 도달 불가 |
| 단일 GPU의 실제 hit rate는? | **3.76%** (97블록) |
| 2차 계층을 64배 붙이면? | 계층 합산 hit **14.7%**, SLO 충족률 **42.3% → 49.3%** |
| 복원 vs 재계산 손익분기? | DRAM **1토큰**, CXL 2, NVMe 11 → 블록 하나만 재사용돼도 복원이 이득 |
| 용량이 부족할 때 정책이 주는 차이? | reuse-value가 LRU 대비 **+7.3pp**(toolagent), **+29.7pp**(멀티에이전트) |

결론 한 줄: **용량이 hit rate를 정하고, hit rate가 TTFT를 정하며, 대역폭은 TPOT 하한을 정한다.
단일 노드에서 묶이는 쪽은 대역폭이 아니라 용량이다.**

## 하드웨어 실측 (RTX 3090 Ti, 2026-12-02)

`python -m kvtier.cli calibrate --model qwen3-8b --hf Qwen/Qwen3-8B` 한 번으로 가정값이 측정값으로 바뀐다.

| 항목 | 가정값 | 실측값 | 메모 |
|---|---|---|---|
| device read 대역폭 | 806 GB/s | **937 GB/s** | `bw_eff` 0.80 → **0.93** |
| dense FP16 GEMM | 80 TFLOPS(스펙) | **80.6 TFLOPS** | 스펙의 99%+ |
| prefill 효율 `flops_eff` | 0.35 | **0.616** | Qwen3-8B 실제 forward 피팅 |
| host→device 링크 | 25 GB/s (PCIe 4.0 가정) | **11.5 GB/s** | 이 보드는 **PCIe 3.0 x16** |
| 전송 고정비용 | 0.3 ms/call | **0.033 ms/call** | |
| **KV 바이트/토큰** | 147,456 | **147,456** | `past_key_values` 실측 — **오차 0** |
| **가중치 바이트** | 15.26 GiB | **15.26 GiB** | 오차 0 |
| TPOT 바이트 하한 | 20.3 ms | **17.4 ms** | 보정 후 |
| 실제 TPOT (HF eager) | — | **113 ms** | 런타임 오버헤드 **95.7 ms/token** |

두 가지가 중요하다.

1. **이 프로젝트의 핵심 공식이 실측으로 검증됐다.** KV 바이트/토큰과 가중치 바이트가 오차 0으로 일치한다.
2. **디코드 실측을 "대역폭 효율"로 역산하면 안 된다.** 측정 TPOT은 바이트 하한의 6.5배인데, 그 차이는
   대역폭이 아니라 런타임 비용(HF eager는 CUDA 그래프 없이 레이어마다 파이썬 디스패치)이다. 그래서
   `bw_eff`는 마이크로벤치에서, 런타임 비용은 `decode_overhead_ms`로 분리해 기록한다
   ([D-11](docs/06-DECISIONS.md)).

![실측 대 모델](figures/calibration.png)

전송 크기가 작으면 링크 대역폭을 못 쓴다는 것도 실측됐다. **64 KiB 전송은 피크의 16%**, 2 MiB에서 92%,
16 MiB에서 100%. vLLM이 KV 전송 단위를 0.5~2 MB로 키운 이유가 이 곡선이다.

![전송 크기별 복원 대역폭](figures/link_chunks.png)

## 메커니즘 실측 — 실제 KV 텐서 2계층 (RTX 3090 Ti)

vLLM은 Windows 네이티브를 지원하지 않지만, **이 프로젝트가 주장하는 메커니즘 자체**는 실물로 잴 수 있습니다.
[kvtier/kvexp.py](kvtier/kvexp.py)는 HF forward 주위에 블록 단위·접두사 연속 2계층 KV 캐시
(GPU + pinned host)를 직접 구현해, 실제 KV 텐서와 실제 PCIe 전송으로 TTFT를 측정합니다.

**(A) 실제 trace — Mooncake toolagent ×0.25, GPU 2.5 GiB + host 10 GiB, 39요청**

| 구성 | TTFT p50 | TTFT 평균 | 히트 요청 평균 | 미스 요청 평균 | 토큰 재사용 | GPU/host 히트 |
|---|---|---|---|---|---|---|
| prefix 캐시 없음 | 554 ms | 802 ms | — | 802 ms | 0% | 0 / 0% |
| GPU only (2.5 GiB) | 554 ms | **554 ms** | **355 ms** | 785 ms | 22.4% | 53.8 / 0% |
| GPU + pinned host | 553 ms | **534 ms** | **328 ms** | 829 ms | 25.5% | 53.8 / 5.1% |

중앙값은 거의 안 움직이는데 평균은 **-31%**입니다. 재사용이 일부 요청에 몰려 있기 때문입니다 —
히트한 요청은 355 ms, 미스한 요청은 785 ms로 **2.2배** 차이가 납니다. 평균만 보고 "33% 빨라졌다"고
말하면 과장이고, 중앙값만 보고 "효과 없다"고 말하면 과소평가입니다.

**(B) 에이전트 워크로드 — 16 에이전트 × 24턴, GPU 1.5 GiB + host 10 GiB, 40요청**

| 구성 | TTFT p50 | TTFT 평균 | 토큰 재사용 | GPU 히트 | host 히트 | 축출 |
|---|---|---|---|---|---|---|
| prefix 캐시 없음 | 814 ms | 800 ms | 0% | 0% | 0% | 0 |
| GPU only (1.5 GiB) | 828 ms | 801 ms | **0%** | **0%** | 0% | **36** |
| GPU + pinned host | **129 ms** | **348 ms** | 56.4% | 0% | **60%** | 36 |

**GPU 계층만으로는 효과가 0이었습니다.** 36번 전부 축출되어, 다시 쓰일 때쯤이면 이미 사라지고 없습니다.
같은 워크로드에 **2차 계층을 붙이자 TTFT p50이 6.3배(814 → 129 ms)** 빨라졌습니다.
"용량이 병목이지 대역폭이 아니다"라는 이 프로젝트의 결론이, 시뮬레이션이 아니라 실제 텐서에서 그대로 나왔습니다.

**복원 모델 교차검증**: 히트당 평균 1,877토큰 = 264 MiB를 실측 링크 대역폭 11.48 GB/s로 나누면 24.1 ms,
실제 측정된 복원 시간은 24.72 ms — **오차 2.5%**. `tier.py`의 복원 항이 실측으로 검증됐습니다.

![실제 KV 텐서 2계층 측정 (에이전트)](figures/kvexp_agents_measured.png)

## vLLM 서빙 실측 (WSL2, vLLM 0.31.0 / torch 2.13+cu130)

스케줄러·연속 배칭이 있는 **진짜 서빙 엔진**에서도 같은 질문을 물었습니다.
Mooncake toolagent ×0.25를 120요청씩 재생하고, prefix hit rate는 vLLM `/metrics`의 구간 증분으로 집계했습니다.

| 구성 | TTFT p50 | TTFT p99 | TPOT p50 | 처리량 | prefix hit | SLO 충족률 |
|---|---|---|---|---|---|---|
| KV 3 GiB, prefix **OFF** | 1,216 ms | 4,217 ms | 200.2 ms | 2.30 req/s | — | 18.3% |
| KV 3 GiB, prefix **ON** | **857 ms** | 4,166 ms | 131.8 ms | **3.07 req/s** | **30.0%** | **25.8%** |
| KV **1.5 GiB**, prefix ON | 1,648 ms | 6,554 ms | 76.3 ms | 2.63 req/s | 25.8% | 22.5% |

- **prefix caching ON/OFF (동일 3 GiB)**: TTFT p50 **−29.5%**, 처리량 **+33%**, SLO 충족률 **+7.5pp**
- **용량 절반 (3 → 1.5 GiB, prefix ON)**: hit rate 30.0% → 25.8%, TTFT p50 **+92%**, SLO −3.3pp
  → **용량이 곧 TTFT**라는 이 프로젝트의 주장이 서빙 엔진에서 그대로 재현됐습니다
- TPOT이 작은 용량에서 오히려 낮은 건(76 ms) 동시 처리 요청이 줄어 스텝당 읽는 KV가 작아졌기 때문입니다 —
  용량을 줄이면 지연시간 한 축이 좋아 보이지만 TTFT와 처리량을 잃습니다

![vLLM 실측](figures/vllm_bench.png)

**환경 한계 2가지 (실측 중 확인, 문서화)**

| 시도 | 결과 | 원인 |
|---|---|---|
| KV 4.5 GiB | 기동 중 **WSL 세션째 종료** | WDDM이 데스크톱용 메모리를 잡고 있어 WSL의 실사용 GPU 상한이 더 낮음 |
| `--kv-offloading-size 8` | 커넥터 초기화 직후 세션 종료 | WSL GPU 스택이 **pinned host memory를 제공하지 않음**(`Pinned memory is not available on this platform`). 또한 커넥터는 `expandable_segments`와 비호환 |

그래서 **호스트 계층 실측은 vLLM이 아니라 `kvexp`(위 절)가 담당**합니다 — 같은 메커니즘을 직접 구현해
pinned 메모리 없이도 측정할 수 있기 때문입니다.

![용량 대 prefix hit rate](figures/capacity_hitrate_mooncake-toolagent.png)

![계층 구성별 TTFT 분포](figures/ttft_cdf.png)

## 왜 이 프로젝트인가

SK hynix는 SC26에서 "KV Cache Offloading over CXL"(곧 쓸 KV는 HBM·DRAM, 나중에 부를 KV는 CXL 풀)을
시연했고, AI Infra Summit 2026에서 재사용 가치 기반 계층 배치(SALT-KV)를 공개했다. **정량 수치는 비공개다.**
이 저장소는 그 빈칸을 공개 trace와 재현 가능한 코드로 채운다.

차별점은 **접두사 연속성(prefix contiguity)을 축출 정책에 반영**한 것이다. prefix 재사용은 앞에서부터
연속으로만 가능하므로, 얕은 블록을 버리면 그 뒤의 모든 블록이 고립된다. LRU는 이를 모른다.
`reuse-value` 정책은 prefix 깊이와 재사용 횟수로 rank를 매겨 얕은 블록을 끝까지 지킨다.

## 저장소 구조

```
kvtier/           kvcalc(바이트 산수) traces(로더) sim(2계층 캐시) tier(TTFT/TPOT 모델)
                  metrics(서빙 지표) replay(vLLM 재생) plots(그림) cli(엔트리포인트)
notebooks/        b01~b16: 비전공자용 14일 기초 과정, 01~07: 프로젝트 심화 실습 — 설명 → 직접 코딩 → 자동 채점 → 답안
interview/        14일 학습 계획(README) + 면접 Q&A 155개 (AI 기초 55, 프로젝트 기초 50, 심화 50)
demo/             면접관용 데모 (GPU 불필요, 60초)
docs/             기획서·아키텍처·개발계획·체크리스트·목테스트·결정사항·운영가이드
mocktest/         릴리스 게이트 8종 (통과 전 push/merge 금지)
results/          평가 산출물 (JSON + EVAL.md), figures/ 그림 10장
report/           포트폴리오 (HTML/PDF)
tools/            노트북 빌더
```

## 명령어

```powershell
python -m kvtier.cli fetch                               # trace 다운로드
python -m kvtier.cli stats mooncake-toolagent            # 길이 분포 / 재사용 상한
python -m kvtier.cli sweep --trace mooncake-conversation # 용량 sweep + 그림
python -m kvtier.cli demand --trace mooncake-toolagent   # 동시 KV 수요
python -m kvtier.cli tier                                # 복원 vs 재계산 손익분기
python -m kvtier.cli eval --calibrated                   # 전체 평가 (실측 보정값 사용)
python -m kvtier.cli calibrate --hf Qwen/Qwen3-8B        # GPU 실측 → 보정 (CUDA 필요)
python -m kvtier.cli kvexp --hf Qwen/Qwen3-8B            # 실제 KV 텐서 2계층 실측 (CUDA 필요)
python -m kvtier.cli bench --trace mooncake-toolagent --scale 0.25   # vLLM 실측 (서버 필요)
python mocktest/run_mocktest.py                          # 릴리스 게이트
python tools/build_notebooks.py                          # 노트북 재생성
python tools/build_basics.py                             # 기초 과정 노트북(b01~b16) 재생성
```

## 한계 (먼저 밝힌다)

- 단일 소비자 GPU, GDDR6X(HBM 아님), PCIe 3.0(NVLink·CXL 아님)
- **보정은 실측, 캐시 거동은 시뮬레이션이다.** `flops_eff`/`bw_eff`/링크 대역폭은 이 GPU에서 측정했지만
  hit rate는 시뮬레이터 결과이므로, 거기서 나온 시간은 여전히 `model-predicted`로 표기한다
- vLLM 서빙 실측은 **WSL2 + eager 모드**다. torch.compile/CUDA 그래프가 꺼져 있으므로 TPOT 절대값은
  보수적이다 (inductor 캐시 충돌 회피, `06-DECISIONS.md` 참조). 구성 간 비율로 읽어야 한다
- vLLM에서 **KV offload와 4.5 GiB 이상 KV는 WSL 한계로 측정 불가**였다(위 표). 호스트 계층 효과는
  `kvexp`로 직접 측정했다
- `kvexp`의 TTFT는 배칭 없는 단일 요청 기준이다. 서빙 엔진의 절대값과 직접 비교하면 안 되고,
  **구성 간 비율**로 읽어야 한다
- Mooncake trace 1시간 샘플, 요청 4,000건 기준. 절대값이 아니라 **곡선의 형태와 워크로드 간 비율**을 주장한다
- HBM4·CXL 파라미터는 공개 사양 기반 가정이며 측정값이 아니다

전체 목록: [docs/06-DECISIONS.md](docs/06-DECISIONS.md) 오픈 이슈 절.

## 문서

[기획서](docs/01-PLAN.md) · [아키텍처](docs/02-ARCHITECTURE.md) · [개발계획](docs/03-DEV-PLAN.md) ·
[체크리스트](docs/04-CHECKLIST.md) · [Mock Test 가이드](docs/05-MOCKTEST.md) ·
[결정사항·오픈이슈](docs/06-DECISIONS.md) · [운영가이드](docs/07-OPERATIONS.md) ·
[평가 결과](results/EVAL.md)
