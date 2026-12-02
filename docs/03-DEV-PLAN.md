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

## 2. 남은 작업 (하드웨어 실측 — 별도 세션)

| 순서 | 작업 | 예상 | 중단 기준 |
|---|---|---|---|
| H1 | Python 3.12 venv + vLLM 설치(CUDA 13 휠), Qwen3-8B 기동 | 2h | 설치 2회 실패 시 Qwen3-1.7B로 축소 |
| H2 | `--kv-cache-memory-bytes` sweep (1·2·4·6 GiB) × QPS | 3h | OOM 반복 시 `--max-model-len` 축소 |
| H3 | prefix caching on/off × 공유 prefix 길이 | 2h | — |
| H4 | `--kv-offloading-backend native --kv-offloading-size` sweep | 2h | 미지원 버전이면 LMCache로 대체, 안 되면 건너뛰고 기록 |
| H5 | `flops_eff`/`bw_eff` 보정 → 예측 오차표 | 2h | — |
| H6 | T4 보조 실험(대역폭 민감도) | 2h | 선택. 생략 시 보고서에 명시 |

실측이 모델과 어긋나면 **모델을 고치고 결과를 다시 생성한다.** 수치를 손으로 맞추지 않는다.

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
