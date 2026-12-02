# 01. 기획서 — KV-Tier

> Trace-driven Characterization of KV Cache Capacity, Reuse, and Memory-Tier Sensitivity for LLM Serving

## 1. 한 문장 요약

실제 서비스 trace(Mooncake FAST'25)에서 **KV 캐시의 재사용 구조**를 측정하고, 단일 소비자 GPU(RTX 3090 Ti)에서
**용량 / 재사용 / 계층 대역폭**이 TTFT·TPOT·SLO 충족률을 어떻게 바꾸는지 정량화한다. 그 결과를 보정된 해석 모델로
HBM·CXL 계층까지 외삽한다.

## 2. 문제 정의

LLM 추론에서 KV 캐시는 "계산을 메모리로 바꾸는 장치"다. 문제는 세 가지가 동시에 걸린다.

| 축 | 물리 제약 | 증상 |
|---|---|---|
| 용량 | Qwen3-8B bf16은 토큰당 **144 KiB**. 24 GB GPU에 가중치 15.26 GiB를 올리면 KV에 남는 공간은 **6.82 GiB = 49,697 토큰** | 재사용 가능한 prefix가 있어도 캐시에 못 담아 재계산 |
| 대역폭 | 디코드는 매 스텝 가중치+KV 전체를 읽는 memory-bound 연산 → 3090 Ti 1,008 GB/s에서 **TPOT 하한 20.3 ms** | 배치를 키워도 KV 읽기량이 같이 늘어 TPOT이 안 내려감 |
| 계층 | 2차 계층(호스트 DRAM / CXL 풀)은 용량은 크지만 대역폭·지연이 다름 | 어떤 KV를 어디에 둘지가 성능을 결정 |

업계가 이 문제를 어떻게 보는지는 공개되어 있다. SK hynix는 SC26에서 "KV Cache Offloading over CXL"(곧 쓸 KV는
HBM·DRAM, 나중에 부를 KV는 CXL 풀)을 시연했고, AI Infra Summit 2026에서 SALT-KV(재사용 가치와 저장 비용을 함께
평가해 HBM/DRAM/SSD에 배치)를 공개했다. **정량 수치는 비공개다.** 이 프로젝트는 그 빈칸을 공개 trace와 재현
가능한 코드로 채운다.

## 3. 연구 질문과 가설

| ID | 질문 | 가설 | 측정 산출물 |
|---|---|---|---|
| RQ1 | 실제 trace의 prefix 재사용률과 동시 KV 수요는 얼마인가 | 대화형 < 에이전트형, 수요는 단일 GPU 용량을 수십 배 초과 | `results/trace_stats.json`, `demand.json` |
| RQ2 | GPU KV 용량과 hit rate의 관계는 어떤 곡선인가 | 무릎점이 존재하고, 실제 trace의 무릎점은 TB 규모 | `capacity_sweep.json`, 그림 1 |
| RQ3 | 2차 계층을 더하면 얼마나 회복되는가 | 회복량은 **대역폭보다 용량**에 민감 | `slo_whatif.json`, 그림 4·6 |
| RQ4 | 재사용 가치 기반 배치가 LRU보다 유리한가 | 용량이 부족할 때만 유리, 충분하면 무차별 | `policy_gain`, 그림 1 |

## 4. 핵심 아이디어 (차별화)

prefix 재사용은 **접두사 연속(prefix-contiguous)** 이다. 블록 0을 버리면 그 뒤 블록이 캐시에 남아 있어도
재사용할 수 없다. LRU는 이 구조를 모른다. 그래서 `reuse-value` 정책을 만들었다.

```
eviction rank = clamp(min(prefix_depth, 15) - min(freq-1, 3), 0, 15)
→ rank가 높은(깊고 덜 쓰인) 블록부터 축출, 같은 rank 안에서는 LRU
```

얕은 블록(시스템 프롬프트, 도구 정의, 대화 앞부분)을 끝까지 지켜서 뒤쪽 재사용 기회를 살린다.
이것이 SALT-KV가 말하는 "재사용 가치 기반 계층 배치"의 축소 모형이다.

## 5. 범위

**포함**
- 공개 trace 분석 (Mooncake conversation / toolagent / synthetic, 합성 멀티에이전트)
- 블록 단위 2계층 prefix 캐시 시뮬레이터 (LRU / FIFO / 무한 / reuse-value)
- 해석 모델 (TTFT = 재계산 + 복원, TPOT = 읽은 바이트 / 대역폭), break-even 계산
- 실측 경로: vLLM 서버에 trace를 재생하는 replayer (prefix 구조 보존)
- 외삽: HBM4 / CXL 풀 파라미터 what-if (전부 `model-predicted` 표기)

**제외 (의도적)**
- 다중 GPU, disaggregated prefill/decode — 장비 1대로 검증 불가
- Vidur 시뮬레이터 — 공식 프로파일에 3090 Ti가 없어 프로파일링 비용이 5일 예산을 넘음
- SGLang 비교 — 두 번째 엔진 튜닝은 결론을 바꾸지 않음
- 학습(training) 메모리 실측 — 노트북 7번에서 회계 수식과 계산으로만 다룬다

## 6. 성공 기준

| 등급 | 조건 |
|---|---|
| 필수 | `python -m kvtier.cli eval` 이 GPU 없이 재현되고, 모든 보고 수치가 `results/`에서 생성됨 / mock test 전체 통과 |
| 목표 | 용량-hit rate 곡선의 무릎점, 정책 간 차이, 계층 추가 효과를 각각 하나의 수치 문장으로 제시 |
| 도전 | 3090 Ti 실측으로 `flops_eff`·`bw_eff` 보정, 예측 오차 명시 |

## 7. 측정된 결과 (요약, 2026-12-02 실행 / 3090 Ti 실측 보정 후)

### 7.0 하드웨어 실측으로 확인된 것

- **KV 바이트/토큰 147,456 B와 가중치 15.26 GiB가 실측과 오차 0으로 일치** (Qwen3-8B `past_key_values` 직접 측정)
- device read 대역폭 **937 GB/s**(스펙의 93%), dense FP16 GEMM **80.6 TFLOPS**(스펙의 99%)
- 이 보드의 host→device 링크는 **PCIe 3.0 x16, 11.5 GB/s** — 가정했던 25 GB/s의 절반 이하
- 전송 크기별 달성 대역폭: 64 KiB **16%**, 512 KiB 77%, 2 MiB 92%, 16 MiB 100% → 작은 블록은 손해
- 실제 TPOT 113 ms vs 바이트 하한 17.4 ms → 차이 95.7 ms는 **런타임 비용**이지 GPU 한계가 아니다 (D-11)


- Mooncake conversation: 요청 4,000건, 입력 p50 7,884토큰, 블록 재사용 33.8%(무한 캐시 상한)
- Mooncake toolagent: 재사용 52.1% — 에이전트 워크로드가 더 캐시 친화적
- 무릎점(무한 캐시의 90% 도달): conversation **2,304 GiB**, toolagent **1,152 GiB** → 단일 GPU로는 도달 불가
- 단일 3090 Ti(97블록 = 6.82 GiB)의 실제 GPU hit rate: **3.76%**
- 2차 계층 64배 추가 시 계층 합산 hit rate **14.7%**, SLO 충족률 **42.3% → 49.3% (+7.0pp)**
  (8배만 붙이면 +0.2pp — 효과는 대역폭이 아니라 **용량**에서 나온다)
- 복원 vs 재계산 break-even: DRAM **1토큰**, CXL 2, NVMe 11 → 한 블록만 재사용돼도 복원이 이득
- 용량이 부족할 때 reuse-value가 LRU 대비 toolagent **+7.3pp**, 멀티에이전트 **+29.7pp**

## 8. 위험과 대응

| 위험 | 영향 | 대응 |
|---|---|---|
| Python 3.14에 vLLM 미지원 | 실측 경로 차단 | 분석/시뮬레이션은 GPU 독립 설계. 보정은 Python 3.11 venv + torch cu128로 **수행 완료**, vLLM 서빙 실측만 WSL2 대기 (운영가이드 §3) |
| 소비자 GPU는 HBM/CXL이 아님 | 외삽 신뢰도 | 절대값 대신 곡선 형태·비율을 주장, 외삽은 전부 `model-predicted` 표기 |
| trace 길이가 단일 GPU에 과대 | 실측 불가 | `Trace.scaled()`로 길이만 축소하고 hash 구조 보존, 축소 비율 명시 |
| trace 라이선스 불확실 | 재배포 위험 | `data/`는 git 제외, 다운로드 스크립트만 커밋 |

## 9. 연결 문헌

PagedAttention/vLLM(SOSP'23) · RadixAttention/SGLang · Mooncake(FAST'25) · Splitwise(ISCA'24) ·
DistServe(OSDI'24) · Sarathi-Serve · LMCache · CacheBlend · FlexGen · LoRA · QLoRA · BurstGPT(KDD'25)
