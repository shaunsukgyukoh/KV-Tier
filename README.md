# KV-Tier

**실제 서비스 trace로 LLM KV 캐시의 용량·재사용·메모리 계층 민감도를 정량화한다.**
GPU 없이 13초면 전부 재현된다.

> Trace-driven characterization of KV cache capacity, reuse, and memory-tier sensitivity for LLM serving.
> Qwen3-8B / RTX 3090 Ti / Mooncake FAST'25 traces.

```powershell
pip install -r requirements.txt
python -m kvtier.cli eval          # 전체 평가 (13초, GPU 불필요) → results/ + figures/
python demo/run_demo.py --fast     # 면접관용 1분 데모
```

## 3분 요약

| 질문 | 측정값 |
|---|---|
| 토큰 하나의 KV는? | Qwen3-8B bf16 **144 KiB** (512토큰 블록 = 72 MiB) |
| 24 GB 카드가 담을 수 있는 KV는? | 가중치 15.26 GiB를 뺀 **6.82 GiB = 49,697 토큰 = 97 블록** |
| 실제 트래픽의 재사용 가능 prefix는? | 대화형 **33.8%**, 에이전트형 **52.1%** (무한 캐시 상한) |
| 그걸 다 담으려면? | 무릎점(상한의 90%) **1.1 ~ 2.3 TiB** → 단일 GPU로 도달 불가 |
| 단일 GPU의 실제 hit rate는? | **3.76%** (97블록) |
| 2차 계층을 64배 붙이면? | 계층 합산 hit **14.7%**, SLO 충족률 **30.9% → 38.2%** |
| 복원 vs 재계산 손익분기? | DRAM·CXL **1토큰**, NVMe **6토큰** → 블록 하나만 재사용돼도 복원이 이득 |
| 용량이 부족할 때 정책이 주는 차이? | reuse-value가 LRU 대비 **+7.3pp**(toolagent), **+29.7pp**(멀티에이전트) |

결론 한 줄: **용량이 hit rate를 정하고, hit rate가 TTFT를 정하며, 대역폭은 TPOT 하한을 정한다.
단일 노드에서 묶이는 쪽은 대역폭이 아니라 용량이다.**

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
notebooks/        기술면접 실습 7종 — 설명 → 직접 코딩 → 자동 채점 → 답안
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
python -m kvtier.cli eval                                # 전체 평가
python -m kvtier.cli bench --trace mooncake-toolagent --scale 0.25   # vLLM 실측 (GPU 필요)
python mocktest/run_mocktest.py                          # 릴리스 게이트
python tools/build_notebooks.py                          # 노트북 재생성
```

## 한계 (먼저 밝힌다)

- 단일 소비자 GPU, GDDR6X(HBM 아님), PCIe(NVLink·CXL 아님)
- 하드웨어 실측은 미수행. `tier.Calibration`의 `flops_eff=0.35`, `bw_eff=0.80`은 **가정값**이고,
  시간 예측과 SLO 수치는 전부 `model-predicted`로 표기했다
- Mooncake trace 1시간 샘플, 요청 4,000건 기준. 절대값이 아니라 **곡선의 형태와 워크로드 간 비율**을 주장한다
- HBM4·CXL 파라미터는 공개 사양 기반 가정이며 측정값이 아니다

전체 목록: [docs/06-DECISIONS.md](docs/06-DECISIONS.md) 오픈 이슈 절.

## 문서

[기획서](docs/01-PLAN.md) · [아키텍처](docs/02-ARCHITECTURE.md) · [개발계획](docs/03-DEV-PLAN.md) ·
[체크리스트](docs/04-CHECKLIST.md) · [Mock Test 가이드](docs/05-MOCKTEST.md) ·
[결정사항·오픈이슈](docs/06-DECISIONS.md) · [운영가이드](docs/07-OPERATIONS.md) ·
[평가 결과](results/EVAL.md)
