# KV-Tier — Notion 정리본

> 이 파일은 **Notion 붙여넣기 전용**입니다. Notion 페이지에서 `/` → `Markdown 가져오기`,
> 또는 이 파일 전체를 복사해 페이지에 붙여넣으면 제목·표·체크박스가 그대로 변환됩니다.
> 대상 페이지: `https://app.notion.com/p/3c67e6095b8a80b1bf88cf7534c9ba4e`
> (이 세션에는 Notion 커넥터가 연결되어 있지 않아 자동 반영은 불가 — `06-DECISIONS.md` O-06)

---

## 프로젝트 한 줄

실제 서비스 trace로 LLM KV 캐시의 **용량 · 재사용 · 메모리 계층 민감도**를 정량화하고,
단일 소비자 GPU 실측 경로와 보정 가능한 해석 모델로 HBM/CXL 계층까지 외삽한다.

- 저장소: https://github.com/shaunsukgyukoh/KV-Tier
- 모델/장비: Qwen3-8B (bf16) / RTX 3090 Ti 24 GB / Mooncake FAST'25 trace
- 재현: `pip install -r requirements.txt` → `python -m kvtier.cli eval` (13초, GPU 불필요)

## 핵심 결과 (2026-12-02 실행, 3090 Ti 실측 보정 후)

| 항목 | 값 |
|---|---|
| KV 바이트/토큰 (Qwen3-8B bf16) | 144 KiB (512토큰 블록 = 72 MiB) — **실측 오차 0** |
| 3090 Ti의 KV 가용 공간 | 6.82 GiB = 49,697 토큰 = 97 블록 (가중치 15.26 GiB, 실측 일치) |
| TPOT 바이트 하한 | 17.4 ms/token (≈57 tok/s), 능선점 79 FLOP/B |
| 재사용 상한 — 대화형 / 에이전트형 | 33.8% / 52.1% |
| 무릎점 (상한의 90%) | conversation 2,304 GiB · toolagent 1,152 GiB · 합성 에이전트 36 GiB |
| 동시 KV 수요 p99 (1시간 샘플) | 약 90 GiB |
| 단일 GPU 실제 hit rate | 3.76% |
| 2차 계층 추가 시 SLO 충족률 | GPU만 42.3% → +DRAM 8배 42.5% → **+CXL급 64배 49.3%** |
| 복원 vs 재계산 손익분기 | DRAM 1토큰, CXL 2, NVMe 11 |
| reuse-value vs LRU (동일 용량) | +7.3pp (toolagent), +29.7pp (멀티에이전트) |

**결론**: 용량 → hit rate → TTFT. 대역폭은 TPOT 하한. 단일 노드에서 묶이는 쪽은 **용량**.

## 하드웨어 실측 (`kvtier calibrate`)

| 측정 | 가정값 | 실측값 |
|---|---|---|
| device read 대역폭 | 806 GB/s | **937 GB/s** (bw_eff 0.93) |
| dense FP16 GEMM | 80 TFLOPS 스펙 | **80.6 TFLOPS** (99%+) |
| prefill 효율 flops_eff | 0.35 | **0.616** (Qwen3-8B forward 피팅) |
| host→device 링크 | 25 GB/s (PCIe 4.0 가정) | **11.5 GB/s** (실제는 PCIe 3.0 x16) |
| 전송 고정비용 | 0.3 ms/call | **0.033 ms/call** |
| KV 바이트/토큰 · 가중치 | 공식값 | **오차 0으로 일치** |
| 실제 TPOT (HF eager) | — | **113 ms** → 런타임 오버헤드 95.7 ms/token |
| 전송 크기별 대역폭 | — | 64 KiB **16%** / 2 MiB 92% / 16 MiB 100% of peak |

두 가지 교훈:

1. 핵심 공식(KV 바이트/토큰, 가중치)은 실측으로 **검증**됐다.
2. 디코드 실측을 "대역폭 효율"로 역산하면 안 된다. 차이는 GPU가 아니라 **런타임 비용**이다 (D-11).

## 메커니즘 실측 (`kvexp`, 실제 KV 텐서 2계층)

vLLM이 Windows에서 막혀서, HF forward 주위에 블록 단위·접두사 연속 2계층 KV 캐시를 직접 구현해
실제 텐서와 실제 PCIe 전송으로 측정했다 (D-12).

| 워크로드 / 구성 | TTFT p50 | TTFT 평균 | 토큰 재사용 | 히트 | 축출 |
|---|---|---|---|---|---|
| Mooncake toolagent ×0.25 — 캐시 없음 | 554 ms | 802 ms | 0% | — | 0 |
| — GPU 2.5 GiB | 554 ms | 554 ms | 22.4% | GPU 53.8% | 21 |
| — GPU + host 10 GiB | 553 ms | 534 ms | 25.5% | +host 5.1% | 21 |
| 16 agents × 24턴 — 캐시 없음 | 814 ms | 800 ms | 0% | — | 0 |
| — GPU 1.5 GiB | 828 ms | 801 ms | **0%** | **0%** | **36** |
| — GPU + host 10 GiB | **129 ms** | **348 ms** | 56.4% | host 60% | 36 |

- 실제 trace: 평균만 **-31%**, 중앙값은 그대로. 재사용이 일부 요청에 몰려 있다(히트 355 ms vs 미스 785 ms).
- 에이전트: **GPU 단독 효과 0%** (36번 전부 축출) → 2차 계층 추가로 **p50 6.3배**.
  "용량이 병목이다"가 실물에서 재현됐다.
- **복원 모델 교차검증**: 264 MiB ÷ 실측 11.48 GB/s = 24.1 ms 예측 vs 실측 24.72 ms → **오차 2.5%**.

## 차별화 포인트

prefix 재사용은 **접두사 연속**이다. 얕은 블록을 버리면 그 뒤 블록 전부가 고립된다.
LRU는 이 구조를 모른다. `reuse-value` 정책은

```
rank = clamp(min(depth,15) - min(freq-1,3), 0, 15)   # 클수록 먼저 축출
```

로 얕고 자주 쓰이는 블록을 보호한다. SK hynix SALT-KV가 말하는 "재사용 가치 기반 계층 배치"의
공개 데이터 기반 축소 모형이다.

## vLLM 서빙 실측 (WSL2, vLLM 0.31.0, eager)

| 구성 | TTFT p50 | p99 | TPOT p50 | 처리량 | prefix hit | SLO |
|---|---|---|---|---|---|---|
| KV 3 GiB, prefix OFF | 1,216 ms | 4,217 | 200.2 ms | 2.30 req/s | — | 18.3% |
| KV 3 GiB, prefix ON | **857 ms** | 4,166 | 131.8 ms | **3.07** | 30.0% | **25.8%** |
| KV 1.5 GiB, prefix ON | 1,648 ms | 6,554 | 76.3 ms | 2.63 | 25.8% | 22.5% |

- prefix ON/OFF(동일 용량): TTFT p50 **−29.5%**, 처리량 **+33%**, SLO **+7.5pp**
- 용량 절반: hit 30.0→25.8%, TTFT p50 **+92%** → **용량이 곧 TTFT**
- 측정 불가(환경 한계): KV 4.5 GiB(WDDM 상한), KV offload(WSL이 pinned host memory 미제공)

## 산출물 체크리스트

- [x] 코드 패키지 `kvtier/` (8 모듈, 자기 검증 `demo()` 내장)
- [x] 평가 파이프라인 `cli.py eval` — E1~E6, 그림 10장, `results/EVAL.md`
- [x] 단위 테스트 18개 (시뮬레이터 불변식 포함)
- [x] 문서 7종 (기획·아키텍처·개발계획·체크리스트·목테스트·결정사항·운영)
- [x] 기술면접 실습 노트북 7종 (실습 + 자동 채점 + 답안)
- [x] 면접관용 데모 (`demo/run_demo.py`, 60초, GPU 불필요)
- [x] 포트폴리오 PDF (`report/KV-Tier-Portfolio.pdf`)
- [x] 릴리스 게이트 (`mocktest/run_mocktest.py`, 8종 검사)
- [x] GPU 실측 보정 (`kvtier calibrate`) → `flops_eff`/`bw_eff`/링크 대역폭 측정값 반영
- [x] 메커니즘 실측 (`kvexp`, 실제 KV 텐서 2계층)
- [x] vLLM 서빙 실측 (WSL2, prefix on/off + KV 용량 2수준)
- [x] 태그 `v1.0`
- [ ] 지원서 제출

## 학습 로드맵 (노트북)

| # | 주제 | 핵심 실습 |
|---|---|---|
| 01 | KV 캐시 바이트 계산 | bytes/token 공식, GQA 절감, 동시 수용 요청 수 |
| 02 | Prefix 캐시 시뮬레이터 | 접두사 연속 히트 계산, LRU 직접 구현, reuse-value rank |
| 03 | Prefill/Decode와 Roofline | TPOT 하한, arithmetic intensity, 재계산 vs 복원 |
| 04 | 실제 trace 분석 | 재사용 상한, 동시 KV 수요, 무릎점 탐색 |
| 05 | 메모리 계층 배치 | break-even 이진탐색, TTFT 예측, GDSF식 배치 점수 |
| 06 | 서빙 지표와 SLO | TTFT/TPOT/goodput, Prometheus 구간 증분, 배치 sweep |
| 07 | 양자화·PEFT 메모리 | 학습 메모리 16 B/param 회계, LoRA/QLoRA, INT4 TPOT 효과 |

## 오픈 이슈

| ID | 이슈 | 다음 행동 |
|---|---|---|
| O-01 | Mooncake / Azure trace 라이선스 미확인 | 저장소 LICENSE 확인 (현재 `data/` git 제외) |
| ~~O-02~~ | ~~GPU 보정 미수행~~ → **완료** | — |
| O-02b | vLLM 서빙 실측 미수행 (Windows 미지원 + C: 여유 2 GB) | WSL vhdx를 D:로 이전 후 수행 |
| O-08 | HF eager 디코드 오버헤드 95.7 ms/token | vLLM 런타임의 오버헤드 측정 |
| O-03 | Ampere FP8 KV 지원 불확실 | 3090 Ti에서 `--kv-cache-dtype fp8` 시도 결과 기록 |
| O-04 | Mooncake 입력 길이가 단일 GPU에 과대 | `--scale` 민감도 부록 |
| O-05 | T4 보조 실험 미수행 | Colab T4에서 1.7B TPOT만 측정 |
| O-06 | Notion 자동 반영 불가 | 커넥터 연결 시 자동화 |
| O-07 | 에이전트 trace(LMCache/TraceLab) 미연동 | `traces.SOURCES`에 HF 데이터셋 추가 |

## 면접 준비 핵심 문답 (요약)

- **KV 크기 공식**: `2 × L × H_kv × d_head × dtype × 토큰수`. GQA로 H_kv가 작아져 Qwen3-8B는 4배 절감.
- **prefill vs decode**: GEMM/compute-bound vs GEMV/memory-bound. 후자가 TPOT을 지배.
- **왜 메모리 회사 이슈인가**: TPOT은 대역폭이, TTFT은 용량이 정한다. 재계산은 제곱, 복원은 선형.
- **offload는 언제 이득?** 블록 하나만 재사용되면 항상. 진짜 제약은 용량과 hit rate.
- **정책 개선 여지**: 접두사 연속성 때문에 depth가 가치에 직접 들어간다 → reuse-value.
- **일반화**: 절대값이 아니라 보정된 모델과 곡선의 형태를 일반화. 외삽은 model-predicted 표기.
