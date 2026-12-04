# 07. 운영 가이드

## 1. 설치 (분석·시뮬레이션, GPU 불필요)

```powershell
git clone https://github.com/shaunsukgyukoh/KV-Tier
cd KV-Tier
pip install -r requirements.txt
python -m pytest tests -q
```

Python 3.10 이상이면 된다(개발 환경은 3.14.6). 외부 의존성은 numpy·matplotlib·pytest·nbformat·requests뿐이다.

## 1.1 기기별 환경 (2026-12-04 기준, 세 대 모두 `main` @ 453d568에서 게이트 6/6 PASS)

| | 분석 · 게이트 인터프리터 | 측정 인터프리터 |
|---|---|---|
| **Windows 11** (RTX 3090 Ti) | Python 3.14.6 — numpy 2.5.2, matplotlib 3.11.2, pytest 9.2.0, nbformat 5.11.1, requests 2.34.2 | `.venv-hw` 3.11.0 — torch 2.11.0+cu128, transformers 5.25.0 |
| **Jetson AGX Orin 64GB** (Ubuntu 20.04, JetPack 5.1, L4T R35.2.1) | `.venv` Python 3.11.16 — numpy 2.4.6, matplotlib 3.11.2, pytest 9.2.0, nbformat 5.11.1, requests 2.34.2 | `.venv-hw` 3.8.10 — torch 2.0.0+nv23.05, CUDA 11.4, transformers 4.46.3 |
| **macOS 27.2.1** (Apple M1 Pro, arm64) | `.venv` Python 3.10.8 — numpy 2.2.6, matplotlib 3.10.9, pytest 9.2.0, nbformat 5.11.1, requests 2.34.2 | 없음 (torch 미설치, 측정 대상 아님) |

**맞춰야 하는 것과 달라도 되는 것을 구분한다.**

- 맞춘다: git 커밋, `requirements.txt`의 하한선(numpy≥1.24, matplotlib≥3.7, pytest≥7.4, nbformat≥5.9,
  requests≥2.31 — Python 3.8에서도 설치 가능), 각 기기에서 게이트 통과.
- 달라도 된다: 측정 스택. JetPack이 Python과 torch를 고정하고 Mac에는 CUDA가 없다. 이 차이가 결함이
  아니라 **교차 비교의 전제**이며, 그래서 모든 측정 수치는 기기별로 표기한다.

### 포터빌리티 검증 (Mac, Apple M1 Pro)

`python -m kvtier.cli eval --calibrated` 결과가 Windows에서 커밋한 것과 **바이트 단위로 동일**했다 —
`summary.json`, `capacity_sweep.json`, `demand.json`, `slo_whatif.json`, `trace_stats.json`, `EVAL.md` 전부.
OS도 아키텍처(x86-64 vs arm64)도 numpy 버전도 다른데 숫자가 같다는 뜻이고, 분석 경로가 결정론적이라는
증거다. PNG만 matplotlib 래스터화 차이로 달라지는데, 이는 수치가 아니라 렌더링 문제다.

이 검증이 실제 버그를 하나 잡았다: `eval --limit` 기본값이 3000인데 커밋된 결과와 모든 문서는 4000이어서,
README대로 실행하면 레포와 다른 숫자가 나왔다. 기본값을 4000으로 바꾸고
`test_eval_default_reproduces_committed_results`로 고정했다.

## 2. 매일 쓰는 명령

```powershell
python -m kvtier.cli fetch                       # Mooncake trace 3종을 data/ 로
python -m kvtier.cli stats mooncake-toolagent    # 길이 분포와 블록 재사용 상한
python -m kvtier.cli sweep --trace mooncake-conversation --limit 4000
python -m kvtier.cli demand --trace mooncake-toolagent
python -m kvtier.cli tier --model qwen3-8b --gpu rtx3090ti
python -m kvtier.cli eval --limit 4000           # 전체 평가(13초) + 그림 10장
python demo/run_demo.py --fast                   # 데모
python mocktest/run_mocktest.py                  # 릴리스 게이트
```

산출물 위치: `results/*.json`, `results/EVAL.md`, `figures/*.png`, `figures/demo/*.png`.

## 3. 하드웨어 실측 환경

### 3.1 GPU 보정 (Windows 네이티브, 실행 완료)

분석용 인터프리터(Python 3.14)에는 CUDA 빌드가 없으므로 **측정 전용 venv를 Python 3.11로** 만든다.
C: 여유가 작으면 캐시를 전부 D:로 돌린다(이 프로젝트의 실제 환경).

```powershell
py -3.11 -m venv .venv-hw
$env:PIP_CACHE_DIR="D:\pipcache"; $env:TMPDIR="D:\tmp"; $env:HF_HOME="D:\hf"
.\.venv-hw\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv-hw\Scripts\python.exe -m pip install numpy matplotlib transformers accelerate
.\.venv-hw\Scripts\python.exe -c "import torch; print(torch.cuda.get_device_name(0))"
```

측정 실행:

```powershell
$env:HF_HOME="D:\hf"; $env:DISABLE_KERNEL_MAPPING="1"   # transformers v5가 triton 커널을 받지 않게
.\.venv-hw\Scripts\python.exe -m kvtier.cli calibrate                              # 마이크로벤치만
.\.venv-hw\Scripts\python.exe -m kvtier.cli calibrate --model qwen3-8b --hf Qwen/Qwen3-8B
python -m kvtier.cli eval --calibrated                                            # 측정값으로 전체 재생성
```

`calibrate`가 재는 것과, 그 값이 모델의 어디로 들어가는지:

| 측정 | 모델 반영 위치 | 비고 |
|---|---|---|
| device read 대역폭 | `Calibration.bw_eff` | TPOT 바이트 하한 |
| dense FP16 GEMM | 상한 확인용 | prefill 상한 |
| 실제 prefill 시간 | `Calibration.flops_eff` (모델 피팅) | 어텐션·레이어노름·런치 비용 포함 |
| pinned H2D 대역폭 / 고정비용 | `TIERS["dram-pcie4"]` | KV 복원 경로 |
| `past_key_values` 실제 바이트 | `kvcalc` 검증 | 예측과 일치해야 함 |
| HF eager 디코드 오버헤드 | `Calibration.decode_overhead_ms` (기본 미적용) | GPU 한계가 아니라 런타임 비용 |

> **주의**: 디코드 TPOT을 "대역폭 효율"로 역산하면 안 된다. HF eager는 CUDA 그래프가 없어
> 레이어마다 파이썬 디스패치가 들어가고, 그 비용이 바이트 하한보다 훨씬 크다. 그래서 `bw_eff`는
> 마이크로벤치에서, 런타임 비용은 `decode_overhead_ms`로 **따로** 잡는다.

### 3.2 메커니즘 실측 — 실제 KV 텐서 2계층 (Windows 네이티브, 실행 완료)

vLLM 없이도 **이 프로젝트가 주장하는 메커니즘 자체**는 실측할 수 있다. `kvtier/kvexp.py`는
HF forward 한 번 주위에 블록 단위·접두사 연속 2계층 KV 캐시를 직접 구현한다. 스케줄러도 배칭도
CUDA 그래프도 없으므로, 여기서의 TTFT는 정확히 `prefill + restore` — `tier.py`가 모델링하는 그 값이다.

```powershell
$env:HF_HOME="D:\hf"; $env:DISABLE_KERNEL_MAPPING="1"
$env:PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
.\.venv-hw\Scripts\python.exe -m kvtier.cli kvexp `
  --hf Qwen/Qwen3-8B --model qwen3-8b --trace mooncake-toolagent --scale 0.25 `
  --block 256 --limit 40 --gpu-gib 2.5 --host-gib 10
```

세 가지 구성을 같은 요청열에 대해 비교한다.

| 구성 | 무엇을 검증하나 |
|---|---|
| no prefix cache | 기준선 — 매번 전체 prefill |
| GPU only (N GiB) | 용량 제한이 실제로 축출을 일으키고 hit rate를 깎는가 |
| GPU + pinned host (M GiB) | 축출된 KV를 호스트에서 **실제 PCIe 전송으로** 복원하면 얼마나 회복되나 |

산출물: `results/kvexp.json`, `figures/kvexp_measured.png`. 모델이 아니라 **측정값**이다.

주의: GPU 캐시 용량은 가중치가 차지하고 남은 공간보다 작게 잡아야 한다(8B면 2~3 GiB).
`--block`은 전송 단위이기도 하므로 256토큰(= 36 MiB)처럼 충분히 커야 §3.1의 전송 효율 곡선에서
손해를 보지 않는다.

### 3.3 vLLM 서빙 실측 (WSL2)

vLLM은 Windows 네이티브를 지원하지 않으므로 WSL2에서 돌린다. 이 호스트에서 실제로 밟은 순서:

**(1) WSL 준비** — 구버전 WSL은 커널 업데이트가 필요하고 그 설치는 **관리자 승인**이 필요하다
(`wsl --update`를 관리자 cmd에서 1회 실행).

**(2) 메모리 상한 확인** — `%USERPROFILE%\.wslconfig`가 `memory=2GB`로 묶여 있으면 모델이 안 올라간다.

```ini
[wsl2]
memory=32GB
swap=8GB
processors=8
localhostForwarding=true
```

**(3) 배포판을 D:로 이전** — rootfs vhdx는 기본적으로 C:에 있다. C: 여유가 없으면 옮긴다.
구버전 WSL에는 `--manage --move`가 없으므로 export/import를 쓴다. **export 성공을 확인한 뒤에만
unregister** 한다(되돌릴 수 없다). tar는 백업으로 남긴다.

```powershell
wsl --shutdown
wsl --export Ubuntu-22.04 D:\wsl\ubuntu2204.tar          # 18 GB, 약 7분
wsl --unregister Ubuntu-22.04                             # C: 20 GB 회수
wsl --import Ubuntu-22.04 D:\wsl\Ubuntu-22.04 D:\wsl\ubuntu2204.tar --version 2
```

import 후에는 기본 사용자가 root가 된다. 설치를 끝낸 뒤 `/etc/wsl.conf`에 `[user] default=<이름>`을
넣고 `wsl --shutdown`으로 복원한다.

**(4) vLLM 설치** (Ubuntu 22.04의 python3.10으로 충분하다)

```bash
apt-get install -y python3.10-venv python3-pip
python3 -m venv /opt/vllm && /opt/vllm/bin/pip install -U pip
/opt/vllm/bin/pip install vllm        # 이 호스트: vllm 0.31.0 / torch 2.13+cu130
/opt/vllm/bin/python -c "import torch; print(torch.cuda.get_device_name(0))"
```

**(5) 모델을 WSL 로컬 디스크로 복사** — `/mnt/d`는 9p 경유라 15 GB 로딩이 느리다. 서버를 여러 번
띄우는 스윕에서는 한 번 복사해두는 편이 빠르다 (`HF_HOME=/root/hf`).

**(6) 스윕 실행** — 스크립트는 `experiments/wsl/`에 있다 (WSL에서는 `/mnt/d/...` 경로로 접근).

```powershell
.\experiments\run_vllm_sweep.ps1              # 구성마다 wsl --shutdown → run_cfg.sh
python -m kvtier.cli benchsum                 # bench.jsonl → 표 + figures/vllm_bench.png
```

`run_cfg.sh`는 **구성 하나당 WSL 세션 하나**를 쓴다. WSL은 실행 프로세스가 끝나면 VM 세션을 내리고
그때 서버도 함께 죽으므로, 이 구조가 곧 뒷정리다.

### 이 환경에서 실제로 밟은 함정 (전부 재현됨)

| 증상 | 원인 | 조치 |
|---|---|---|
| `FileNotFoundError: 'ninja'` | torch.compile이 `ninja`를 PATH에서 찾음 | `pip install ninja` + `export PATH="/opt/vllm/bin:$PATH"` |
| `nvcc fatal: Unknown option '--compress-mode=size'` | flashinfer JIT이 이미지의 구버전 `/usr/local/cuda/bin/nvcc`를 씀 | `VLLM_USE_FLASHINFER_SAMPLER=0` (샘플링은 측정 대상 아님) |
| `InductorError: module ... has no attribute 'call'` | inductor 캐시 충돌 | 캐시 삭제 + `--enforce-eager` (모든 구성에 동일 적용) |
| `Free memory ... less than desired GPU memory utilization (0.92)` | 기본 0.92 = 22 GiB > 실제 여유 21.9 GiB | `--gpu-memory-utilization 0.85` (KV 용량은 `--kv-cache-memory-bytes`가 고정) |
| 스윕이 첫 구성 후 통째로 종료 | `pkill -f "vllm serve"`가 **WSL 세션 래퍼까지 매칭** | 패턴 kill 금지. 구성 전환은 `wsl --shutdown` |
| `Wsl/Service/ERROR_NETNAME_DELETED` | GPU를 쥔 엔진을 SIGKILL | 같음 — kill 대신 세션 종료로 정리 |
| KV 4.5 GiB에서 기동 중 세션 종료 | WDDM이 데스크톱용 메모리를 점유해 WSL의 실사용 상한이 더 낮음 | 3 GiB 이하로 측정, 한계로 기록 |
| offload 커넥터가 기동 직후 종료 | WSL GPU 스택이 pinned host memory 미제공 + `expandable_segments` 비호환 | 호스트 계층은 `kvexp`로 측정 (D-12) |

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

### 3.4 Jetson AGX Orin 64GB (JetPack 5.1, 실행 완료)

두 번째 대역폭 점, 통합 메모리, NVMe 계층을 위한 장비. 결정 배경은 D-14·D-15, 남은 제약은 O-12·O-13.

```bash
# 측정 전 1회, 사람이 실행 (sudo). 이후 GPU min=max=cur=1300.5 MHz를 sysfs로 확인
sudo jetson_clocks
# torch: NVIDIA의 JP5.1 cp38 휠만 동작한다 (PyPI 휠은 Jetson CUDA 불가)
python3.8 -m venv .venv-hw
curl -LO https://developer.download.nvidia.com/compute/redist/jp/v511/pytorch/torch-2.0.0+nv23.05-cp38-cp38-linux_aarch64.whl
.venv-hw/bin/pip install ./torch-2.0.0+nv23.05-cp38-cp38-linux_aarch64.whl "numpy<1.25" "matplotlib<3.8" transformers==4.46.3 accelerate
# libopenblas.so.0가 없으면: sudo 없이 deb를 풀어 venv에 넣고 .pth로 미리 로드
apt-get download libopenblas0-pthread && dpkg -x libopenblas0-pthread_*.deb x && cp -a x/usr/lib/aarch64-linux-gnu/openblas-pthread/* .venv-hw/lib/extra/
echo "import ctypes; ctypes.CDLL('$PWD/.venv-hw/lib/extra/libopenblas.so.0', mode=ctypes.RTLD_GLOBAL)" > .venv-hw/lib/python3.8/site-packages/00_jetson_openblas.pth
# 분석·게이트용 인터프리터는 별도 (저장소 코드는 3.10+ 문법)
uv venv .venv --python 3.11 && uv pip install --python .venv/bin/python -r requirements.txt

.venv-hw/bin/python -m kvtier.cli calibrate --gpu orin-agx-64 --model qwen2.5-7b \
    --hf Qwen/Qwen2.5-7B-Instruct --out calibration_orin.json
.venv-hw/bin/python -m kvtier.cli kvexp --hf Qwen/Qwen2.5-7B-Instruct --model qwen2.5-7b \
    --trace mooncake-conversation --scale 0.25 --block 256 --limit 400 --max-tokens 4096 \
    --gpu-gib 2 --sweep 2,8,16 --l2 both --host-gib 16 --nvme-gib 32 --out kvexp_orin_sweep.json
```

- **출력 파일은 전부 새 이름**이다(`calibration_orin.json`, `calibration_report_orin.json`,
  `figures/*_orin*.png`). `--out`이 기본값이 아니면 calibrate가 그림·리포트에 접미사를 붙인다.
- 장비 상태는 `nvidia-smi` 대신 `results/env_orin.csv`(nvpmodel, tegrastats, L4T, 클럭 고정 여부).
- **NVMe 계층**(`--l2 nvme`)은 축출된 KV를 `data/kvspill/`에 파일로 쓰고 `fsync` +
  `posix_fadvise(DONTNEED)`로 페이지 캐시에서 내린다. 61 GB RAM이 디스크 읽기를 숨기지 않게 하기 위해서다.
  복원 시간은 실제 SSD 읽기 + 통합 풀 내 복사다. 설정이 끝나면 파일은 지운다.
- **통합 메모리 주의**: 호스트 계층과 GPU 캐시가 **같은 LPDDR5 풀**을 쓴다. 그래서 "pinned host" 행은
  PCIe 결과가 아니라 풀 내부 복사 엔진(35.8 GB/s) 결과이고, 그 용량은 GPU 캐시와 경쟁한다. NVMe는 경쟁하지 않는다.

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

- 커밋: 코드, `results/`, `figures/`, `report/`, `docs/`
- 비커밋: `data/`(라이선스), `.venv*`, `__pycache__`, `*.part`
- 푸시 전 반드시 `python mocktest/run_mocktest.py` → PASS
