# 04. 체크리스트

## A. 환경 (한 번)

- [x] Python 3.10+ 설치 확인 (`python --version` → 3.14.6)
- [x] 의존성 설치 (`pip install -r requirements.txt`)
- [x] GPU/드라이버 확인 (`nvidia-smi` → RTX 3090 Ti 24 GB, 610.88)
- [x] 저장소 클론 및 `python -m pytest tests -q` 통과
- [ ] (실측용) Python 3.12 venv + vLLM — `07-OPERATIONS.md` §3

## B. 데이터

- [x] `python -m kvtier.cli fetch` 로 Mooncake 3종 다운로드 (8.2 MB)
- [x] `data/`가 `.gitignore`에 포함 — trace 라이선스 미확인 상태로 재배포하지 않음
- [ ] Azure 2023/2024, BurstGPT 추가 (선택, `traces.SOURCES`에 URL 있음)
- [x] 각 trace의 블록 크기(Mooncake = 512토큰) 기록

## C. 분석·평가 (매 변경 후)

- [x] `python -m kvtier.cli eval --limit 4000` 성공, 13초 내 완료
- [x] `results/summary.json`, `results/EVAL.md`, `figures/*.png` 10장 생성
- [x] 보고 수치가 전부 `results/`에서 생성됨 (손으로 적은 숫자 없음)
- [x] 외삽 그림에 `model-predicted` 표기
- [x] 시뮬레이터 불변식 테스트 통과 (접두사 연속 / 부분 블록 / 계층 회복 / 정책 비열화)

## D. 하드웨어 실측

### D-1. GPU 보정 (완료, 2026-12-02)

- [x] 측정 전용 Python 3.11 venv + torch cu128 (캐시 전부 D:)
- [x] `kvtier calibrate --model qwen3-8b --hf Qwen/Qwen3-8B` 실행
- [x] device read 대역폭 937 GB/s, GEMM 80.6 TFLOPS, 링크 11.5 GB/s, 고정비용 0.033 ms 측정
- [x] KV 바이트/토큰·가중치 바이트가 예측과 **오차 0**임을 확인
- [x] 디코드 오버헤드를 대역폭과 분리 기록 (HF eager 95.7 ms/token)
- [x] `eval --calibrated`로 전체 결과 재생성, EVAL.md에 보정 출처 명시
- [x] 보정 전후 비교 그림 (`figures/calibration.png`, `figures/link_chunks.png`)

### D-1b. 메커니즘 실측 — 실제 KV 텐서 2계층 (완료, 2026-12-02)

- [x] `kvexp`로 GPU/host 2계층 캐시를 실제 텐서로 구현해 측정 (`results/kvexp*.json`)
- [x] 실제 trace: 평균 TTFT 802 → 554 → 534 ms, 히트 요청 355 ms vs 미스 785 ms
- [x] 에이전트: GPU 단독 히트 0%(축출 36회) → 2차 계층 추가 시 p50 814 → 129 ms
- [x] 복원 시간이 실측 링크 대역폭으로 설명되는지 교차검증 (오차 2.5%)
- [x] 한계 명시: 배칭·스케줄러 없음, 구성 간 비율로만 해석

### D-2. vLLM 서빙 실측 (보류 — O-02b)

- [ ] WSL2 Ubuntu에 vLLM 설치 (C: 여유 확보 또는 vhdx를 D:로 이전)
- [ ] 서버 기동: `--kv-cache-memory-bytes`로 KV 용량 **명시 고정** (gpu_memory_utilization 무시됨)
- [ ] 설정당 워밍업 1회 + 본 측정 3회, p50/p99와 표준편차 기록
- [ ] `/metrics`의 `vllm:prefix_cache_hits / queries` 증분으로 hit rate 계산
- [ ] 버전·드라이버·클럭·전력 제한을 `results/env.csv`에 기록
- [ ] vLLM 런타임의 `decode_overhead_ms` 측정해 HF eager 수치와 비교

## E. 문서

- [x] 01 기획서 / 02 아키텍처 / 03 개발계획 / 04 체크리스트 / 05 mock test / 06 결정·오픈이슈 / 07 운영가이드
- [x] README에 재현 명령 3줄과 핵심 그림 포함
- [x] 한계(Threats to validity) 절이 결과 절과 같은 비중
- [x] Notion 정리본 (`docs/NOTION.md`)

## F. 교육용 노트북

- [x] 7개 주제, 각 노트북에 "무엇을 왜 만들었나 → 개념 → 직접 코딩(TODO) → 자동 채점 → 답안지" 구조
- [x] 비전공자 기준 용어 설명, 수식은 산수로 분해
- [x] `nbformat`으로 전부 열림, 각 노트북에 답안 셀 존재
- [x] 정답 코드가 실제 `kvtier` 결과와 일치하는지 자동 검증(`mocktest`)

## G. 포트폴리오 / 제출

- [x] `report/portfolio.html` → `report/KV-Tier-Portfolio.pdf`
- [x] 면접관용 데모 (`demo/run_demo.py`, 60초 내, GPU 불필요)
- [x] 데모 실행 결과 스크린샷 또는 콘솔 출력 예시 포함
- [ ] 지원서에 저장소 링크 + PDF 첨부

## H. 릴리스 게이트

- [x] `python mocktest/run_mocktest.py` 전체 PASS
- [x] PASS 이후에만 `git push` / `main` 병합 (2026-12-02, 8/8 PASS 후 `feat/harness` → `main`)
- [x] 태그 `v1.0` 생성
