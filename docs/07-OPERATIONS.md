# 07. 운영 가이드

## 1. 설치 (분석·시뮬레이션, GPU 불필요)

```powershell
git clone https://github.com/shaunsukgyukoh/KV-Tier
cd KV-Tier
pip install -r requirements.txt
python -m pytest tests -q
```

Python 3.10 이상이면 된다(개발 환경은 3.14.6). 외부 의존성은 numpy·matplotlib·pytest·nbformat·requests뿐이다.

## 2. 매일 쓰는 명령

```powershell
python -m kvtier.cli fetch                       # Mooncake trace 3종을 data/ 로
python -m kvtier.cli stats mooncake-toolagent    # 길이 분포와 블록 재사용 상한
python -m kvtier.cli sweep --trace mooncake-conversation --limit 4000
python -m kvtier.cli demand --trace mooncake-toolagent
python -m kvtier.cli tier --model qwen3-8b --gpu rtx3090ti
python -m kvtier.cli eval --limit 4000           # 전체 평가(13초) + 그림 10장
python demo/run_demo.py --fast                   # 면접관용 데모
python mocktest/run_mocktest.py                  # 릴리스 게이트
```

산출물 위치: `results/*.json`, `results/EVAL.md`, `figures/*.png`, `figures/demo/*.png`.

## 3. 하드웨어 실측 환경 (vLLM)

로컬 Python 3.14에는 vLLM 휠이 없다. **별도 3.12 venv**를 만든다.

```powershell
py -3.12 -m venv .venv-vllm
.\.venv-vllm\Scripts\Activate.ps1
nvidia-smi                      # CUDA 13 지원 드라이버인지 먼저 확인 (610.88 = OK)
pip install vllm                # 0.33+ 휠은 CUDA 13 전용. 드라이버가 낮으면 0.32.x 고정
pip install requests
```

서버 기동 — **KV 용량을 명시 고정**하는 것이 이 실험의 핵심이다.

```powershell
vllm serve Qwen/Qwen3-8B `
  --dtype bfloat16 `
  --max-model-len 16384 `
  --kv-cache-memory-bytes 4294967296 `   # 4 GiB. 이 값을 sweep 한다
  --enable-prefix-caching `
  --block-size 16 `
  --port 8000
```

CPU offloading 추가:

```powershell
  --kv-offloading-backend native --kv-offloading-size 16
```

재생 및 측정:

```powershell
python -m kvtier.cli bench --trace mooncake-toolagent --scale 0.25 `
  --limit 300 --concurrency 32 --max-output 64 --tag "kv4GiB_prefixON"
```

결과는 `results/bench.jsonl`에 append 된다(`tag`로 설정을 구분).

### 측정 규칙

- 설정마다 **워밍업 1회 + 본 측정 3회**, p50/p99와 표준편차를 함께 기록한다.
- `--scale`을 쓰면 보고서에 축소 비율을 반드시 적는다.
- prefix hit rate는 `/metrics`의 `vllm:prefix_cache_hits ÷ vllm:prefix_cache_queries` **증분**으로 계산한다
  (누적값이므로 구간 차이를 봐야 한다). 외부 계층 히트는 `vllm:external_prefix_cache_*`로 따로 집계된다.
- 버전·드라이버·클럭·전력 제한을 `results/env.json`에 남긴다:
  ```powershell
  nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,power.limit --format=csv > results\env.csv
  ```

## 4. 트러블슈팅

| 증상 | 원인 | 조치 |
|---|---|---|
| vLLM 설치 후 CUDA 에러 | 0.33+ 휠이 CUDA 13 전용 | 드라이버 업데이트, 또는 `pip install "vllm==0.32.*"` |
| 서버 기동 시 OOM | 가중치 15.3 GiB + KV 지정값이 24 GB 초과 | `--kv-cache-memory-bytes` 축소 또는 `--max-model-len` 축소 |
| KV 블록 수가 기대와 다름 | `gpu_memory_utilization`이 개입 | `--kv-cache-memory-bytes` 지정 시 해당 값은 무시됨. 기동 로그의 블록 수를 기록 |
| T4에서 prefill이 비정상적으로 느림 | SM75는 FlashAttention 불가 → Triton 폴백 | 정상. 보고서에 백엔드와 함께 기록. bf16 대신 `--dtype half` |
| `bench`가 전부 실패 기록 | 서버 미기동 / 모델 ID 불일치 | `--base-url`, `--model-id`를 서버의 `/v1/models` 값과 맞춘다 |
| 그림이 비어 있음 | 해당 trace 로드 실패 | `results/trace_stats.json`의 `error` 필드 확인 |
| `eval`이 수 분 이상 | `--limit`이 큼 | `--limit 2000`, `--sample-ms 10000` |

## 5. 결과 해석 가이드 (수치를 읽는 순서)

1. `summary.json → envelope`: 이 GPU가 애초에 담을 수 있는 KV 토큰 수와 TPOT 하한.
2. `trace_stats`: 재사용 **상한**(무한 캐시). 이 숫자보다 높은 hit rate는 불가능하다.
3. `knee`: 그 상한의 90%에 도달하는 최소 용량. 단일 GPU 용량과 비교한다.
4. `policy_gain`: 용량이 부족한 구간에서만 정책이 의미 있다는 증거.
5. `demand_gib`: 워크로드가 요구하는 동시 KV. 장비 선택(24/80/141 GB)의 근거.
6. `slo`: 계층 구성별 SLO 충족률. 여기서만 TTFT 절대값이 등장하고, 전부 model-predicted다.

## 6. 포트폴리오 PDF 재생성

```powershell
# Edge(또는 Chrome) 헤드리스로 HTML → PDF
& "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe" `
  --headless --disable-gpu --no-pdf-header-footer `
  --print-to-pdf="D:\projects\KV-Tier\report\KV-Tier-Portfolio.pdf" `
  "file:///D:/projects/KV-Tier/report/portfolio.html"
```

Edge 경로가 다르면 `(Get-Command msedge).Source` 또는 Chrome으로 대체한다.
`report/portfolio.html`은 A4 인쇄 CSS(`@page`)를 포함하므로 브라우저 인쇄 대화상자에서 저장해도 동일하다.

## 7. 저장소 위생

- 커밋: 코드, `results/`, `figures/`, `report/`, `notebooks/`, `docs/`
- 비커밋: `data/`(라이선스), `.venv*`, `__pycache__`, `*.part`
- 푸시 전 반드시 `python mocktest/run_mocktest.py` → PASS
