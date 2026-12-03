# 06. 결정사항 및 오픈 이슈

형식: 결정 / 맥락 / 대안 / 근거 / 되돌리는 조건.

---

## D-01. 시뮬레이터를 직접 만든다 (Vidur를 쓰지 않는다)

- **맥락**: 용량·대역폭 what-if가 필요하다. Vidur(MLSys'24)가 그 일을 한다.
- **대안**: Vidur 사용.
- **근거**: Vidur 공식 프로파일은 A100/H100/A40뿐이라 3090 Ti는 직접 프로파일링해야 한다.
  반면 필요한 것은 "블록 단위 prefix 재사용 + 2계층 배치"로, 300줄짜리 시뮬레이터로 충분하다.
- **되돌리는 조건**: 다중 GPU나 클러스터 스케줄링까지 주장하려 할 때. 그때는 Vidur 프로파일링이 더 싸다.

## D-02. GPU 독립 경로를 먼저 완성한다

- **맥락**: 로컬 Python이 3.14인데 vLLM 휠은 3.12 이하 + CUDA 13 전용이다.
- **대안**: 먼저 3.12 venv와 vLLM을 설치하고 실측부터 한다.
- **근거**: 설치 리스크가 산출물 전체를 막는 구조는 나쁘다. 분석·시뮬레이션·그림·문서를 먼저 완성하면
  실측은 보정(calibration)으로 뒤에 붙는다. 실제로 `eval`이 13초에 끝나 반복 비용이 거의 없다.
- **되돌리는 조건**: 없음. 실측은 H1~H6(개발계획 §2)으로 이월.

## D-03. 축출 정책은 rank 버킷 LRU로 구현한다

- **맥락**: `reuse-value` 정책의 첫 구현은 점수 최소값 O(n) 스캔이었고, 4,000요청 × 16,384블록에서
  10분을 넘겨 timeout 됐다.
- **대안**: 힙, 샘플링(Redis식 K개 후보), 버킷.
- **근거**: 버킷은 O(1)이고 정책 의미도 보존한다(깊은 블록 우선 축출, 동일 rank 내 LRU).
  힙은 키 갱신이 번거롭고, 샘플링은 결과에 난수가 섞인다.
- **되돌리는 조건**: rank를 연속값으로 다뤄야 하는 정책(예: 비용 가중 실수 점수)을 비교할 때.

## D-04. 실측 벤치는 `vllm bench serve`가 아니라 자체 replayer

- **맥락**: prefix 공유 구조를 보존한 트래픽이 필요하다.
- **대안**: `vllm bench serve --dataset-name prefix_repetition`.
- **근거**: Mooncake의 `hash_ids`를 그대로 보존하려면 "같은 hash → 같은 토큰 블록" 매핑이 필요하다.
  `to_prompt_tokens()`가 hash를 시드로 결정론적 토큰을 생성해 이를 만족한다. 도착 시각 재생도 필요했다.
- **되돌리는 조건**: 공식 벤치에 trace-replay + hash 보존이 들어오면 교체.

## D-05. KV 용량은 `--kv-cache-memory-bytes`로 고정한다

- **맥락**: vLLM 0.34는 `gpu_memory_utilization` 기본값이 1.0이고 KV를 워밍업 이후 잔여 메모리로 잡는다.
- **근거**: 재현성. `kv_cache_memory_bytes`를 지정하면 `gpu_memory_utilization`은 무시되므로 용량 sweep의
  독립 변수를 정확히 통제할 수 있다.
- **되돌리는 조건**: 없음. 버전·블록 크기와 함께 보고서에 기록.

## D-06. 외삽은 전부 `model-predicted`로 표기한다

- **맥락**: HBM4·CXL 풀 수치는 측정할 수 없다.
- **근거**: 소비자 GPU 실측으로 HBM 세대 성능을 주장하면 그 보고서는 신뢰를 잃는다. 주장하는 것은
  **곡선의 형태와 비율**이고, 절대값 외삽은 모델 예측임을 그림 제목에 박아 둔다.
- **되돌리는 조건**: 해당 하드웨어 실측 데이터를 얻었을 때.

## D-07. `data/`는 커밋하지 않는다

- **근거**: Mooncake 저장소의 LICENSE를 직접 확인하지 못했다(아래 O-01). 다운로더만 커밋하면
  재현성은 유지되고 재배포 위험은 없다.

## D-08. FP8 KV는 분석식으로만 다룬다

- **맥락**: Ampere(3090 Ti)에서 vLLM FP8 KV 지원 여부에 대한 보고가 엇갈린다.
- **근거**: 용량 2배 효과는 산수로 확정적(`kv_tokens_for(..., "fp8")`)이다. 커널 지원 여부는 장비 문제이므로
  실측이 되는 경우에만 덧붙인다.

## D-10. 실측은 vLLM보다 먼저 torch 마이크로벤치 + HF 모델로 한다

- **맥락**: vLLM은 Windows 네이티브를 지원하지 않고(WSL2 필요), 이 호스트는 C: 여유가 2 GB다.
  반면 보정에 필요한 양(`bw_eff`, `flops_eff`, 링크 대역폭)은 서빙 스택 없이도 잴 수 있다.
- **대안**: WSL2를 D:로 이전하고 vLLM부터 설치.
- **근거**: `kvtier/hwbench.py`로 (1) device read 대역폭, (2) dense FP16 GEMM, (3) pinned H2D 대역폭과
  전송 크기별 고정비용, (4) 실제 모델의 prefill/decode, (5) `past_key_values`의 **실제 바이트 수**를
  측정하면 모델의 모든 가정값이 측정값으로 바뀐다. 특히 (5)는 이 프로젝트의 핵심 공식을 직접 검증한다.
  vLLM이 추가로 주는 것은 prefix caching·offload의 **엔진 동작** 검증인데, 그건 시뮬레이터가 담당하는 부분과
  겹치고 설치 비용이 크다.
- **되돌리는 조건**: C: 여유 확보 또는 WSL vhdx를 D:로 이전한 뒤 O-02b 수행.

## D-11. 디코드 측정값을 "대역폭 효율"로 역산하지 않는다

- **맥락**: Qwen3-1.7B 실측 TPOT이 바이트 하한의 약 14배였다(61 ms vs 4.3 ms). 이 비율을 그대로
  `bw_eff`로 쓰면 0.05가 되어, 모든 예측이 GPU 탓으로 20배 느려진다.
- **근거**: 그 차이는 대역폭이 아니라 **런타임 비용**이다. HF eager는 CUDA 그래프가 없고 레이어마다
  파이썬에서 커널을 띄운다. 그래서 `bw_eff`는 마이크로벤치(실측 937 GB/s → 0.93)에서 가져오고,
  런타임 비용은 `Calibration.decode_overhead_ms`로 분리해 **기본값 0으로 두되 측정값을 기록**한다.
  prefill은 반대로 모델 피팅값을 쓴다 — 실제 forward가 포함하는 부대 비용이 의미 있는 크기이기 때문.
- **되돌리는 조건**: vLLM 실측 TPOT을 얻으면 그 런타임의 `decode_overhead_ms`를 채워 함께 보고한다.

## D-12. vLLM이 막히면 메커니즘을 직접 구현해서 잰다

- **맥락**: vLLM 서빙 실측이 두 겹으로 막혔다. Windows 네이티브 미지원 + 이 호스트의 WSL은 커널 업데이트가
  필요한데 그 설치는 관리자 승인(UAC)이 필요해 비대화형 세션에서 끝낼 수 없다. vhdx 이전(20 GB, C:→D:)은
  그 다음 문제다.
- **대안**: 실측을 통째로 포기하고 시뮬레이션만 보고한다 / 사람이 UAC를 눌러줄 때까지 대기한다.
- **근거**: 검증하고 싶은 것은 vLLM이 아니라 **메커니즘**이다 — 접두사 연속 재사용이 정말 prefill을
  건너뛰는가, 용량 제한이 정말 축출을 만드는가, 호스트 복원이 정말 회복시키는가. 그래서 `kvtier/kvexp.py`로
  HF forward 주위에 블록 단위 2계층 KV 캐시를 직접 구현했다(180줄). 실제 KV 텐서, 실제 PCIe 전송,
  실제 TTFT다. 결과적으로 **복원 모델이 오차 2.5%로 검증**됐고, 에이전트 워크로드에서 **GPU 단독 0% 히트 →
  2차 계층 추가 시 p50 6.3배**라는, 시뮬레이션만으로는 못 내놓을 실측을 얻었다.
- **한계**: 스케줄러·연속 배칭·CUDA 그래프가 없으므로 절대값을 서빙 엔진과 비교하면 안 된다.
  구성 간 **비율**로만 읽는다.
- **되돌리는 조건**: WSL 커널 업데이트가 끝나면 vLLM으로 같은 비교를 다시 돌려 두 결과를 나란히 보고한다.

## D-13. vLLM 실측은 WSL2 + eager 모드로 하고, 막힌 축은 막혔다고 적는다

- **맥락**: WSL2에 vLLM 0.31.0을 올려 서빙 실측을 수행했다. 그 과정에서 네 가지가 걸렸고 각각 다르게 처리했다.
- **처리**:
  1. `ninja` 없음 → 설치, `PATH`에 venv `bin` 추가.
  2. flashinfer JIT가 구버전 `/usr/local/cuda/bin/nvcc`의 미지원 옵션(`--compress-mode`)을 씀 →
     `VLLM_USE_FLASHINFER_SAMPLER=0`. 샘플링은 측정 대상이 아니므로 손해 없음.
  3. inductor 캐시 충돌(`module ... has no attribute 'call'`) → 캐시 삭제 + `--enforce-eager`.
     **구성 간 비교가 목적**이므로 모든 구성에 동일하게 적용하고, TPOT 절대값은 보수적이라고 명시.
  4. 기동 시 `gpu_memory_utilization` 기본 0.92(22 GiB) > 실제 여유 21.9 GiB →
     `--gpu-memory-utilization 0.85`. KV 용량은 `--kv-cache-memory-bytes`가 고정하므로 결과에 영향 없음.
- **측정 불가로 남긴 것**: KV 4.5 GiB(기동 중 WSL 세션 종료 — WDDM이 데스크톱 메모리를 점유해 상한이 낮음),
  KV offload(커넥터가 pinned host memory를 요구하는데 WSL GPU 스택이 제공하지 않음, 추가로
  `expandable_segments`와 비호환). **둘 다 "실패"가 아니라 환경 제약으로 기록**하고, 호스트 계층 효과는
  `kvexp`(D-12)로 측정했다.
- **운영 함정 하나 더**: 스크립트에서 `pkill -f "vllm serve"`를 쓰면 WSL 세션 래퍼까지 매칭되어 스윕 자체가
  죽는다. 그리고 GPU를 쥔 엔진을 SIGKILL하면 WSL 세션이 통째로 끊긴다(`ERROR_NETNAME_DELETED`).
  그래서 구성 전환은 `wsl --shutdown`으로 한다.

## D-14. 읽기 대역폭은 모델링하는 접근 패턴(디코드 GEMV)으로, 지속 부하에서 잰다

- **맥락**: Jetson AGX Orin(16 SM, LPDDR5 204.8 GB/s)에서 기존 `measure_read_bandwidth`
  (2 GiB 1-D `sum`→스칼라)가 **70 GB/s**를 냈다. 같은 버퍼를 디코드 모양 GEMV로 읽으면 161 GB/s,
  `sum`도 워밍업을 길게 주면 98.5 GB/s. 같은 장비에서 커널 선택과 측정 길이만으로 2.3배가 갈렸다.
  3090 Ti(84 SM)에서는 같은 `sum`이 스펙의 93%를 냈기 때문에 드러나지 않았던 문제다.
- **원인 두 개**: (1) 스칼라 리덕션은 SM 16개로는 LPDDR5를 포화시키지 못한다 — 프록시 오차가 **장비마다
  다르다**. (2) 짧은 측정은 EMC(메모리 클럭) DVFS에 진다. `jetson_clocks` 전 GEMM도 16.4 → 후 21.4 TFLOPS.
- **결정**: `bw_eff`가 쓰이는 식은 하나, `tpot = (weights + KV) / (hbm_bw · bw_eff)` — 디코드다.
  디코드는 가중치를 `nn.Linear`의 GEMV로 읽는다. 그래서 정식 측정을 **`F.linear(x[1,k], W[n,k])`,
  bf16, 2 GiB, 워밍업 20 · 반복 100 · 3라운드의 중앙값**으로 바꾸고 프로토콜을 페이로드
  (`read_protocol`)에 남긴다. 기존 `sum` 값은 `read_gbps_sum`, 복사는 `copy_gbps`로 함께 기록해
  방법 변경을 감사할 수 있게 한다.
- **측정값 (Orin, clocks pinned)**: GEMV **153.0 GB/s (bw_eff 0.747)**, sum 98.8, copy 168.5.
  실제 Qwen2.5-7B 디코드(ctx 0)는 93.4 ms = 유효 163 GB/s로, 마이크로벤치가 실제 레이어 모양보다
  6% 보수적이다. W의 방향(`u@W[k,n]`은 161, `F.linear`는 123~153)에 따라 수치가 달라지므로
  **모델이 실제로 쓰는 방향**을 고정했다.
- **3090 Ti**: 커밋된 `calibration.json`(937 GB/s, sum 기준)은 건드리지 않는다. 같은 커널로 재측정해
  차이가 의미 있으면 그쪽에서 전체 그림을 재생성한다.
- **교훈**: 1 TB/s 이산 GPU를 포화시키는 마이크로벤치가 16-SM 통합 GPU를 2.3배 과소평가할 수 있다.
  **모델링하는 접근 패턴으로 재라.**
- **주의 — 하한 비율은 동어반복이다**: 두 장비의 TPOT 하한 비(바이트/대역폭)는 정의상 대역폭 비다.
  검증이 되는 것은 **측정 TPOT 대 예측 하한**이다. 3090 Ti는 113 ms vs 하한 17.4 ms(런타임 지배),
  Orin은 93.4 ms vs 하한 99.6 ms(**대역폭 지배** — HF eager의 파이썬 디스패치가 100 ms 하한 뒤에
  숨는다). 같은 런타임이 장비에 따라 반대 영역에 놓인다는 것이 두 번째 점이 주는 정보다.

## D-15. JetPack 5에서는 스택이 아니라 모델을 바꾼다 (Qwen3 → Qwen2.5)

- **맥락**: JetPack 5.1(L4T R35.2.1)의 CUDA torch는 NVIDIA의 cp38 휠(2.0.0+nv23.05)뿐이다
  (Jetson AI Lab 인덱스는 JP6/SBSA만 남음). Python 3.8 → transformers ≤ 4.46.3 → **Qwen3 미지원**
  (4.51+, Python ≥ 3.9 필요). 또한 4.46은 torch < 2.1.1에서 SDPA를 거부한다.
- **대안과 기각 이유**: (a) JetPack 6 재플래시 — 파괴적이고 사용자의 손과 호스트 PC가 필요하며, 얻는 것은
  vLLM인데 Orin의 기여(대역폭·용량·통합 메모리·NVMe)는 vLLM이 필요 없다. 보류. (b) Qwen2 클래스에
  q_norm/k_norm을 덧댄 shim — 모델 레벨 검증의 가치는 **순정 모델 코드가 만든 KV 바이트가 공식과
  일치하는 것**인데, shim이면 우리 코드를 우리 공식과 비교하는 순환이 된다. (c) torch 소스 빌드 — 수 시간.
- **결정**: 4.46이 지원하는 **Qwen2.5-7B-Instruct**(같은 체급, GQA)를 쓰고, `kvcalc.MODELS`의 형상은
  체크포인트의 `config.json`에서 읽고 파라미터 수는 그 형상에서 유도했다(QKV bias, 7B는 lm_head 분리).
  결과: 가중치 **15,231,233,024 B**, KV **57,344 B/token** — 둘 다 오차 0.
- **남는 제약**: 어텐션이 eager다. KV 바이트와 ctx 0 TPOT에는 영향이 없지만, 긴 prefill(2K/4K에서
  예측 대비 −26%/−37%)과 긴 문맥 TPOT(ctx 8192에서 239 ms)은 eager의 어텐션 행렬 실체화 비용이
  섞여 있어 **장비 비교에 쓰지 않는다**(O-12). 환경 처리: openblas는 Ubuntu deb에서 venv로 추출(sudo 없음),
  `transformers`의 `dtype`/`torch_dtype`, 레거시 튜플 캐시는 버전 분기로 흡수.

## D-09. 문서는 한국어, 코드와 주석은 영어

- **근거**: 문서의 주 독자는 한국어 사용자이고, 코드는 공개 저장소에서 제3자가 읽는다. 둘을 섞으면 둘 다 나빠진다.

---

# 오픈 이슈

| ID | 이슈 | 영향 | 현재 처리 | 다음 행동 |
|---|---|---|---|---|
| O-01 | Mooncake / Azure 2024 trace 라이선스 미확인 | 재배포 불가 | `data/` git 제외, URL만 커밋 | 저장소 LICENSE 확인 후 `01-PLAN.md`에 명시 |
| ~~O-02~~ | ~~GPU 보정 미수행~~ | — | **완료 2026-12-02**: `results/calibration.json`, 오차표, `figures/calibration.png` | — |
| ~~O-02b~~ | ~~vLLM 서빙 실측 미수행~~ | — | **완료 2026-12-02**: WSL2 + vLLM 0.31.0, prefix on/off와 KV 용량 2수준 측정 (`results/vllm_summary.json`) | — |
| O-10 | vLLM에서 KV offload·KV 4.5 GiB 측정 불가 (WSL 한계: pinned memory 미제공, WDDM 메모리 상한) | 엔진 레벨 offload 거동 미검증 | 호스트 계층은 `kvexp`로 측정, 한계를 문서에 명시 | 리눅스 네이티브 장비 또는 WSL이 pinned memory를 지원할 때 재시도 |
| O-12 | Orin 측정이 eager 어텐션 (JP5: torch 2.0 + transformers 4.46은 SDPA 거부) | 긴 prefill·긴 문맥 TPOT 절대값이 장비 비교 불가 | KV 바이트·가중치·ctx 0 TPOT만 장비 비교에 사용, `attn_implementation` 기록 | JetPack 6 전환 시 SDPA로 재측정 |
| O-13 | Orin에서 GPU 상주 KV 32 GiB 불가 (가용 46.5 GiB − 가중치 14.2 − eager prefill 활성화 ~10) | GPU 단독 스윕 상한 16 GiB | 32 GiB 지점은 GPU 2 GiB + NVMe 32 GiB로 측정 | 데스크톱 로그아웃 또는 SDPA로 활성화를 줄인 뒤 재시도 |
| O-11 | vLLM 측정이 eager 모드 (inductor 캐시 충돌 회피) | TPOT 절대값이 보수적 | 모든 구성에 동일 적용, 비율로 해석 | 캐시 문제 해결 후 compile 모드로 재측정해 두 값 병기 |
| O-03 | Ampere FP8 KV 지원 불확실 | 용량 2배 실측 불가 | 분석식만 사용 | 3090 Ti에서 `--kv-cache-dtype fp8` 실행 결과 기록 |
| O-08 | HF eager 디코드 오버헤드 95.7 ms/token | TPOT 절대값을 서빙 스택 수치로 읽으면 안 됨 | `decode_overhead_ms`로 분리, 기본 미적용 | vLLM 실측으로 해당 런타임의 오버헤드 측정 |
| O-09 | 8B 실측 시 4K prefill이 24 GB를 꽉 채워 극단적으로 느려짐 | 긴 prefill 측정 불가 | `--prefill-max 1024`로 제한해 측정 | `--max-model-len` 축소 또는 더 큰 카드 |
| O-04 | Mooncake 입력 길이가 단일 GPU에 과대 (p50 7.9K) | TTFT SLO 2초 기준 충족률이 전 시나리오에서 낮음 | `Trace.scaled()` 제공, bench는 `--scale 0.25` | 축소 비율별 민감도를 부록으로 |
| O-05 | T4 보조 실험 미수행 | 대역폭 민감도 실측 근거 1점뿐 | GPU 사양표에 `flash_attention=False` 명시 | Colab/Kaggle T4에서 1.7B 모델로 TPOT만 측정 |
| O-06 | Notion 자동 반영 불가 (MCP 커넥터 없음) | 수동 작업 | `docs/NOTION.md`를 붙여넣기 전용으로 생성 | Notion 커넥터 연결 시 자동화 |
| O-07 | 에이전트 trace(LMCache/TraceLab) 미연동 | 에이전트 주장 근거가 합성 워크로드 | `synthetic_agents()`로 구조 재현 | `traces.SOURCES`에 HF 데이터셋 추가 |
