# 03. 개발 계획

## 0. 진행 원칙

- **한 기능에 깊게 파지 않는다.** 막히면 20분 룰: 우회 가능하면 우회하고 `06-DECISIONS.md`의 오픈 이슈로 남긴 뒤 다음으로 간다.
- **평가는 매 단계 실행한다.** 코드가 늘면 `python -m kvtier.cli eval`을 다시 돌려 수치가 흔들리는지 본다.
- **mock test 통과 전에는 push/merge 없음.** 게이트는 `05-MOCKTEST.md`.

## 1. 단계별 작업 (완료 상태 = 2026-12-02)

| 단계 | 산출물 | 상태 | 검증 |
|---|---|---|---|
| P0 환경 | Python 3.14 + numpy/pandas/matplotlib/pytest/nbformat, 3090 Ti(드라이버 610.88) 확인 | 완료 | `nvidia-smi`, `pip list` |
| P1 산수 | `kvcalc.py` — 모델/GPU 사양, bytes/token, 용량 환산 | 완료 | `python -m kvtier.kvcalc` |
| P2 데이터 | `traces.py` — Mooncake/Azure/BurstGPT 로더 + 합성 에이전트 + 다운로더 | 완료 | 3개 trace 8.2 MB 다운로드 성공 |
| P3 시뮬레이터 | `sim.py` — 2계층 블록 캐시, 4개 정책, 용량 sweep, 동시 수요 | 완료 | 접두사 연속·블록 granularity 테스트 |
| P4 모델 | `tier.py` — TTFT/TPOT/break-even/SLO | 완료 | 단조성·순서 테스트 |
| P5 실측 경로 | `replay.py`, `metrics.py` — vLLM 재생기와 Prometheus 파서 | 완료(서버 미연결) | 파서·요약 단위 테스트 |
| P6 평가 | `cli.py eval` E1~E6 + 그림 10장 + `results/EVAL.md` | 완료 | 13초, 전 지표 생성 |
| P7 문서 | `docs/01~07` + README | 완료 | mock test 문서 존재 검사 |
| P8 교육 | `notebooks/01~07` 기술면접 실습 | 완료 | nbformat 검증 + 답안 셀 존재 검사 |
| P9 포트폴리오 | `report/portfolio.html` → PDF, `demo/` | 완료 | mock test PDF 존재 검사 |
| P10 게이트 | `mocktest/run_mocktest.py` 통과 후 push/merge | 완료 | 아래 §3 |

## 2. 하드웨어 실측

| 순서 | 작업 | 상태 | 결과 |
|---|---|---|---|
| H1 | 측정 환경 구성 (Python 3.11 venv + torch cu128, 캐시 전부 D:) | 완료 | torch 2.11.0+cu128, RTX 3090 Ti 인식 |
| H5 | `kvtier/hwbench.py` — 대역폭·GEMM·PCIe·실모델 prefill/decode·KV 실바이트 | 완료 | `results/calibration.json`, 오차표, `figures/calibration.png` |
| H5b | 측정값으로 모델 보정 후 전체 재생성 | 완료 | `kvtier.cli eval --calibrated` |
| H2' | 실제 KV 텐서로 용량 제한 캐시 측정 (`kvexp`) | 완료 | GPU 1.5 GiB에서 **히트 0%, 축출 36회** — 용량 기아를 실물로 포착 |
| H3' | prefix caching on/off 실측 | 완료 | 실제 trace 평균 TTFT **802 → 554 ms**, 히트 요청은 355 ms(미스 785 ms) |
| H4' | 호스트 계층 복원 실측 (실제 PCIe 전송) | 완료 | 에이전트 워크로드 TTFT p50 **814 → 129 ms (6.3배)**, 복원 모델 오차 **2.5%** |
| H0 | WSL2 환경 구축 (커널 업데이트, vhdx C:→D: 이전, vLLM 0.31 설치) | 완료 | C: 여유 2→22 GB 회수, WSL 메모리 2→32 GB |
| H2 | vLLM KV 용량 sweep (3 GiB vs 1.5 GiB) | 완료 | 용량 절반 → hit 30.0%→25.8%, TTFT p50 **+92%** |
| H3 | vLLM prefix caching on/off | 완료 | 동일 용량에서 TTFT p50 **−29.5%**, 처리량 **+33%**, SLO **+7.5pp** |
| H4 | vLLM KV offload sweep | **측정 불가** | WSL GPU 스택이 pinned host memory 미제공 → 커넥터 초기화 시 세션 종료 (호스트 계층은 `kvexp`로 대체 측정) |
| H6 | T4 보조 실험(대역폭 민감도) | 미수행 | 선택 과제 (O-05) |

실측이 모델과 어긋나면 **모델을 고치고 결과를 다시 생성한다.** 수치를 손으로 맞추지 않는다.
실제로 그렇게 했다: 디코드 실측이 바이트 하한의 14배로 나오자 `bw_eff`를 낮추는 대신
`decode_overhead_ms`라는 런타임 항을 새로 만들었다(`06-DECISIONS.md` D-11).

### 측정 결과 요약 (RTX 3090 Ti, 2026-12-02)

| 측정 | 가정값 | 실측값 |
|---|---|---|
| device read 대역폭 | 806 GB/s (= 1008 × 0.80) | **937 GB/s** (bw_eff 0.93) |
| dense FP16 GEMM | 80 TFLOPS 스펙 | **79.8 TFLOPS** (스펙의 99.8%) |
| prefill 효율 `flops_eff` | 0.35 | **0.25** (실제 forward 피팅) |
| host→device 링크 | 25 GB/s (PCIe 4.0 가정) | **11.7 GB/s** (이 보드는 PCIe 3.0 x16) |
| 전송 고정비용 | 0.3 ms/call | **0.033 ms/call** |
| KV 바이트/토큰 | 공식값 | **공식값과 정확히 일치** |

### 메커니즘 실측 결과 (`kvexp`, Qwen3-8B)

| 워크로드 / 구성 | TTFT p50 | TTFT 평균 | 토큰 재사용 | 히트 | 축출 |
|---|---|---|---|---|---|
| toolagent ×0.25 — 캐시 없음 | 554 ms | 802 ms | 0% | — | 0 |
| toolagent ×0.25 — GPU 2.5 GiB | 554 ms | 554 ms | 22.4% | GPU 53.8% | 21 |
| toolagent ×0.25 — GPU + host 10 GiB | 553 ms | 534 ms | 25.5% | +host 5.1% | 21 |
| 16 agents — 캐시 없음 | 814 ms | 800 ms | 0% | — | 0 |
| 16 agents — GPU 1.5 GiB | 828 ms | 801 ms | **0%** | **0%** | **36** |
| 16 agents — GPU + host 10 GiB | **129 ms** | **348 ms** | 56.4% | host 60% | 36 |

- 실제 trace에서는 **평균만 31% 개선되고 중앙값은 그대로**다. 재사용이 일부 요청에 몰려서다
  (히트 요청 355 ms vs 미스 요청 785 ms).
- 에이전트 워크로드에서는 **GPU 계층 단독으로 효과가 0**이었다. 36번 전부 축출돼 재사용 시점에는
  이미 없다. 2차 계층을 붙이자 **p50이 6.3배** 빨라졌다.
- 복원 모델 교차검증: 1,877토큰 = 264 MiB ÷ 실측 11.48 GB/s = 24.1 ms 예측, 실측 24.72 ms — **오차 2.5%**.

## 3. 작업 분해 규칙

- 한 커밋 = 한 관심사. 코드와 결과 JSON은 같은 커밋에 넣는다(수치의 출처 추적).
- `results/`와 `figures/`는 커밋한다(면접관이 실행 없이 볼 수 있어야 함). `data/`는 제외(라이선스).
- 브랜치: `feat/harness` → mock test 통과 → `main` 병합.

## 4. 일정 (원안 5일 대비 실제)

| 원안 | 실제 |
|---|---|
| Day1 환경·파서 | P0~P2 |
| Day2 trace 분석 | P3·P6 (시뮬레이터가 분석까지 흡수) |
| Day3 용량/prefix 실측 | 시뮬레이션으로 선행, 실측은 H1~H3로 이월 |
| Day4 offload·대역폭·what-if | P4·P6 (해석 모델로 수행) |
| Day5 보고서·포트폴리오 | P7~P10 |

이월 사유: Python 3.14 환경에서 vLLM 설치가 즉시 불가능해, **GPU 독립 경로를 먼저 완성**하는 쪽이
산출물 리스크가 낮다고 판단했다. (`06-DECISIONS.md` D-02)
