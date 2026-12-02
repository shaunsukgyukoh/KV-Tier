# 02. 아키텍처

## 1. 설계 원칙 3개

1. **모든 바이트 수치는 한 곳에서 나온다** — `kvcalc.py`. 보고서·노트북·포트폴리오가 같은 함수를 부른다.
2. **GPU 없이 전부 돌아간다** — 분석·시뮬레이션·그림·평가는 stdlib + numpy + matplotlib만 쓴다.
   GPU가 필요한 코드는 `replay.py` 한 파일에 격리되고, `requests`는 그 안에서 지연 import한다.
3. **모든 모듈은 자기 검증을 들고 다닌다** — 각 모듈의 `demo()`가 assert 묶음이고, pytest가 그걸 그대로 실행한다.
   테스트 프레임워크용 별도 픽스처를 만들지 않았다.

## 2. 데이터 흐름

```
 [공개 trace]                    [합성 워크로드]
 Mooncake jsonl                  synthetic_agents()
 Azure csv / BurstGPT csv              │
       │                               │
       └──────────► traces.py ◄────────┘      Request(ts_ms, input_len, output_len, hash_ids)
                       │                      Trace(requests, block_size, has_prefix)
                       │
         ┌─────────────┼──────────────────────────────┐
         ▼             ▼                              ▼
  stats()        sim.simulate()              sim.concurrent_kv_demand()
  재사용 상한     L1(GPU)+L2(DRAM/CXL)          시간별 KV 수요(GB)
                 블록 단위 / 접두사 연속
                       │
                       │ per_request = (l1_blocks, l2_blocks, miss_blocks)
                       ▼
                   tier.py  ──── kvcalc.py (bytes/token, weights, FLOPs)
                   TTFT = overhead + prefill(miss) + restore(l2)
                   TPOT = (weights + KV) / (BW * bw_eff)
                   breakeven_tokens(), slo_attainment()
                       │
         ┌─────────────┴─────────────┐
         ▼                           ▼
     plots.py                   results/*.json + EVAL.md
     figures/*.png
```

실측 경로는 분리되어 있다.

```
 Trace ──► replay.py ──HTTP/SSE──► vLLM OpenAI 서버 ──► metrics.py ──► results/bench.jsonl
           hash_ids→동일 토큰 블록                      /metrics 스크랩 (prefix hit rate)
```

## 3. 모듈 책임

| 파일 | 책임 | 핵심 함수 | 왜 분리했나 |
|---|---|---|---|
| `kvcalc.py` | 모델/GPU 사양과 바이트 산수 | `kv_bytes_per_token`, `kv_capacity_after_weights`, `ridge_point` | 수치 단일 출처. 여기가 틀리면 전부 틀림 |
| `traces.py` | 포맷이 다른 trace를 하나의 `Request`로 | `fetch`, `load`, `synthetic_agents`, `to_prompt_tokens` | 포맷 지식이 시뮬레이터로 새지 않게 |
| `sim.py` | 블록 캐시 동작 재현 | `PrefixCache`, `simulate`, `capacity_sweep` | 정책 교체가 한 메서드(`_rank`)로 끝나게 |
| `tier.py` | 히트를 시간으로 환산 | `ttft_ms`, `tpot_ms`, `breakeven_tokens`, `slo_attainment` | 보정 스칼라(`Calibration`)를 한 곳에 모아 외삽 책임을 명시 |
| `metrics.py` | 서빙 지표 정의 | `parse_prometheus`, `summarize`, `RequestRecord.tpot` | TTFT/TPOT/goodput 정의를 코드로 고정 |
| `replay.py` | 실측 트래픽 생성 | `send_one`, `replay` | GPU 의존성 격리 |
| `hwbench.py` | GPU 실측과 모델 보정 | `microbenchmarks`, `measure_model`, `run` | 측정 결과는 JSON 데이터로만 다른 모듈에 전달 |
| `kvexp.py` | 실제 KV 텐서로 2계층 캐시 실험 | `TieredKV`, `run_config` | 시뮬레이터가 주장하는 메커니즘(접두사 연속 재사용, 용량 축출, 호스트 복원)을 실물로 재현. `hwbench`와 함께 CUDA가 필요한 두 파일 |
| `plots.py` | 그림 | `fig_*` 6종 | 그림 스타일을 보고서/포트폴리오가 공유 |
| `cli.py` | 재현 엔트리포인트 | `eval`(E1~E6), `bench` | "어떻게 돌리나"에 대한 답이 하나 |

## 4. 시뮬레이터가 꼭 지키는 두 규칙

실제 엔진과 어긋나면 모든 수치가 거짓말이 되는 지점이다. 테스트로 고정했다.

1. **접두사 연속** — 첫 미스에서 히트 집계가 끝난다. 뒤쪽 블록이 캐시에 있어도 못 쓴다.
   (`test_prefix_contiguity_beats_block_presence`)
2. **블록 granularity** — `input_len // block_size`개의 완전 블록만 재사용 대상. 꼬리 부분 블록은 제외.
   (`test_partial_block_is_not_reusable`)

2계층 동작: L1 미스 & L2 히트면 **복원 비용을 물고 히트로 집계**하고 L1으로 승격한다. L1에서 축출된 블록은
L2로 내려간다(write-back). L2는 LRU 고정 — 2차 계층의 정책까지 바꾸면 변수가 2개가 되어 해석이 흐려진다.

## 5. 성능 설계 (왜 13초에 끝나는가)

- 축출은 **rank 버킷별 LRU 큐**로 O(1). 처음엔 점수 최소값 스캔(O(n))으로 썼다가 4,000요청 × 16,384블록에서
  10분 넘게 걸려 버킷 방식으로 바꿨다. 정책의 의미는 유지된다(깊은 블록 우선 축출, 동일 rank 내 LRU).
- 동시 KV 수요는 요청마다 자기가 살아있는 버킷에만 기여하는 O(요청 × 수명/샘플간격) 누적. 전수 스캔 제거.
- 전체 `eval`(3 trace × 16 용량 × 2 정책 + 수요 + what-if + 그림 10장) = **13초**.

## 6. 확장점

| 하고 싶은 것 | 손댈 곳 |
|---|---|
| 새 정책 추가 | `PrefixCache._rank()` + `POLICIES` |
| 새 trace 추가 | `traces.SOURCES` + 로더 하나, `Request`로 변환만 |
| 새 계층(HBM4, CXL 2.0 등) | `tier.TIERS` 한 줄 |
| 실측으로 모델 보정 | `tier.Calibration`의 `flops_eff` / `bw_eff` / `overhead_ms` |
| 새 모델/GPU | `kvcalc.MODELS` / `GPUS` 한 줄 |

## 7. 의도적으로 안 만든 것

- 설정 파일 체계(YAML 로더) — CLI 플래그로 충분. 실험 재현은 `experiments/*.ps1`의 명령 한 줄로 남긴다.
- 데이터베이스 — 결과는 JSON 파일. 수백 행 규모다.
- 플러그인 레지스트리 / 추상 인터페이스 — 구현이 하나뿐인 인터페이스는 비용만 남는다.
- 자체 토크나이저 — 재생에는 결정론적 토큰 ID만 필요하다(`to_prompt_tokens`).
