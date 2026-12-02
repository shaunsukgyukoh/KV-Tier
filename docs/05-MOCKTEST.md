# 05. Mock Test 가이드 (릴리스 게이트)

> **이 게이트가 PASS하기 전에는 `git push`도, `main` 병합도 하지 않는다.**

## 1. 실행

```powershell
python mocktest/run_mocktest.py          # 전체 (약 30~60초)
python mocktest/run_mocktest.py --fast   # 노트북 실행 검사 생략
```

출력 예시:

```
CHECK               RESULT  TIME    DETAIL
dependencies        PASS      1.8s  all present
unit tests          PASS      4.1s  18 passed, 1 warning in 3.7s
eval results        PASS      0.0s  summary + 10 figures OK
docs                PASS      0.0s  8 docs + README
notebook structure  PASS      0.3s  7 notebooks with exercise/test/solution
notebook answers    PASS      6.2s  all notebook answers execute and pass
interviewer demo    PASS      2.9s  KV-Tier demo complete in 0.8s
portfolio pdf       PASS      0.0s  412 KB
MOCK TEST PASSED — safe to push and merge.
```

## 2. 검사 8종과 통과 기준

| # | 검사 | 무엇을 막는가 | 통과 기준 |
|---|---|---|---|
| 1 | dependencies | "내 PC에서만 됨" | numpy·matplotlib·nbformat·pytest import 성공 |
| 2 | unit tests | 시뮬레이터 의미 붕괴 | `pytest tests -q` 전부 통과 (접두사 연속, 부분 블록, 계층 회복, 정책 비열화, CLI 오프라인 eval 포함) |
| 3 | eval results | 재현 불가능한 수치 인용 | `results/summary.json` 존재, bytes/token = 147,456, knee·slo 섹션 비어있지 않음, 그림 ≥ 8장, `EVAL.md` 완성 |
| 4 | docs | 문서 누락·빈 껍데기 | 7개 문서 + NOTION + README 존재, 각 800자 이상 |
| 5 | notebook structure | 실습 없는 실습자료 | 노트북 7개, 각각 `exercise`/`test`/`solution` 태그 보유 |
| 6 | notebook answers | 돌아가지 않는 답안지 | setup+solution 셀 실행 후 test 셀 전부 통과 |
| 7 | interviewer demo | 면접관 앞에서 터짐 | `demo/run_demo.py --fast` 종료코드 0 + 완료 문장 출력 |
| 8 | portfolio pdf | 제출물 없음 | `report/KV-Tier-Portfolio.pdf` 존재, 20 KB 초과 |

GPU 실측 산출물(`results/kvexp*.json`)이 있으면 단위 테스트가 그 형태도 검증한다 —
세 구성이 모두 보고됐는지, 기준선이 정말 아무것도 재사용하지 않았는지(`token_reuse_rate == 0`),
각 구성의 요청 수와 TTFT가 0보다 큰지.

추가로 단위 테스트가 **보정 일관성**을 지킨다. `results/calibration.json`이 있는데
`results/summary.json`이 보정 전 수치면 `test_measured_calibration_is_used_when_present`가 실패한다.
즉 실측을 하고도 `eval --calibrated`를 빼먹은 채로는 게이트를 통과할 수 없다.

## 3. 실패 시 대응

| 실패 | 1차 조치 | 2차 (막히면) |
|---|---|---|
| dependencies | `pip install -r requirements.txt` | 해당 모듈만 빼고 `--fast`로 진행, 06-DECISIONS 오픈이슈에 기록 |
| unit tests | 실패한 assert 메시지가 어떤 불변식인지 확인 → 시뮬레이터 수정 | 테스트가 잘못 가정한 경우만 테스트 수정(사유를 커밋 메시지에) |
| eval results | `python -m kvtier.cli eval --limit 4000` 재실행 | `--limit` 축소 후 축소값을 EVAL.md에 명시 |
| notebook answers | 실패 노트북 이름·예외가 출력됨. 해당 solution 셀만 수정 | 20분 넘기면 해당 문항을 `exercise`에서 `선택 과제`로 내리고 다음으로 |
| demo | `--fast`로 네트워크 의존 제거 | 폴백 경로(합성 워크로드) 동작 확인 |
| portfolio pdf | `07-OPERATIONS.md` §6의 PDF 빌드 명령 재실행 | HTML만 제출하고 PDF는 오픈이슈 |

## 4. 게이트 설계 원칙

- **검사는 서로 숨기지 않는다.** 한 검사가 실패해도 나머지를 끝까지 돌려 전체 실패 목록을 한 번에 본다.
  (하나씩 고치며 8번 돌리는 비용이 더 크다)
- **검사는 산출물을 본다.** "코드가 있다"가 아니라 "결과 JSON과 그림과 PDF가 있다"를 본다.
- **노트북 답안도 테스트 대상이다.** 교육 자료가 돌아가지 않는 사고를 막는다. jupyter 커널 없이
  `nbformat`으로 셀을 읽어 `exec`하므로 추가 의존성이 없다.
- **게이트는 느려도 된다.** 1분이면 사람이 기다릴 수 있다. CI가 아니라 사람의 손이 푸시 직전에 돌린다.

## 5. CI로 올릴 때 (선택)

```yaml
# .github/workflows/mocktest.yml
on: [push, pull_request]
jobs:
  gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12" }
      - run: pip install -r requirements.txt
      - run: python mocktest/run_mocktest.py --fast   # PDF/노트북은 로컬 게이트
```
