# memory-lab — 동반자 AI 기억 시스템

캐릭터와 1:1로 대화하는 동반자 AI의 **기억 부품**을 설계·구현하고, 단순한 방식들과 비교 실험한 저장소입니다.
판단 기준은 상위 작업 공간의 PRD v0.7과 기억 부품 요구사항 v0.1입니다(`../docs/product/`).

| 문서 | 내용 |
|---|---|
| [docs/00-initial-direction.md](docs/00-initial-direction.md) | 기존 설계를 읽기 전에 고정한 첫 방향 |
| [docs/01-direction.md](docs/01-direction.md) | 확인 지점 1: 방향·대안·비용·가정 |
| [docs/02-dataset-spec.md](docs/02-dataset-spec.md) | 평가 데이터 명세 |
| [docs/03-design.md](docs/03-design.md) | 최종 설계 |
| [docs/04-interfaces.md](docs/04-interfaces.md) | 답변·관계·먼저 말 걸기·관리 화면과의 접점 |
| [docs/05-results.md](docs/05-results.md) | 실험 결과와 요구사항별 충족 증거 |
| [docs/06-vs-human-design.md](docs/06-vs-human-design.md) | 사람이 진행한 설계와 같은 점·다른 점 |
| [docs/07-research-log.md](docs/07-research-log.md) | 연구 과정 기록 (실패와 수정 포함) |
| [docs/_artifacts/memory-report.html](docs/_artifacts/memory-report.html) | 최종 보고 페이지 (`python docs/_artifacts/build_report.py`로 결과 JSON에서 생성) |

## 결과 한눈에 (고정 test 셋, 질문 402개)

| 방식 | 회상률 | 누설률 | 정답 없음 판정 |
|---|---|---|---|
| **제안 방식** | **82.4%** | **8.2%** | 62.5% |
| 기억만 (기존 설계형) | 79.2% | 9.5% | 79.2% |
| 흔한 추출 (Mem0식) | 77.6% | 76.2% | 0% |
| 원문 검색 | 76.7% | 39.5% | 0% |
| 최근 대화만 | 69.0% | 46.3% | 0% |

요구사항 충족 여부와 한계는 [docs/05-results.md](docs/05-results.md). 총 API 비용 $13.43.

## 1. 준비

Python 3.11 이상. GPU가 있으면 회상 지연이 목표(150ms) 안에 들어옵니다(CPU만이면 교차 인코더 때문에 느려짐, 결과 문서 참고).

```bash
python -m venv .venv
```

```bash
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

```bash
.venv/Scripts/python -m pip install -e ".[test]"
```

(macOS/Linux는 `.venv/bin/python`. GPU가 없으면 torch를 기본 인덱스에서 설치.)

API 키는 **환경변수로만** 받습니다. 코드·파일·로그에 키를 쓰지 않습니다. 키가 없어도 저장된 응답 캐시로 모든 실험을 다시 돌릴 수 있습니다(아래 3절).

| 변수 | 용도 |
|---|---|
| `GEMINI_API_KEY` | 기억 추출 1순위 (Gemini flash-lite, 무료 등급) |
| `OPENAI_API_KEY` | 기억 추출 대체 (gpt-5.4-nano) |
| `MEMLAB_BUDGET_USD` | 누적 비용 상한, 기본 30 |

## 2. 테스트 (API 불필요)

```bash
.venv/Scripts/python -m pytest -q
```

- `tests/test_engine.py`: 요구사항 ID별 동작 테스트 (가짜 LLM)
- `tests/test_properties.py`: 무작위 대화·장면·통제 조합 수백 개에서 누설·잔여·재등장·예산 불변식

## 3. 실험 재현

정답 파일은 실험 전에 고정했습니다(`data/MANIFEST.json`). 실행기는 해시가 다르면 실행을 거부합니다.

```bash
.venv/Scripts/python -m memlab.eval.freeze verify
```

저장된 LLM 응답(`cache/llm/`)으로 **비용 없이** 최종 숫자 전체를 다시 계산합니다(본 비교, 대화방 없음, 설계 선택별 비교, 규모).

```bash
bash results/replay_final.sh
```

개별 실행 예시:

```bash
.venv/Scripts/python -m memlab.eval.run --split test --systems P,B3,B2,B1,B0 --window 6 --tag final_main --offline
```

```bash
.venv/Scripts/python -m memlab.eval.report results/test_final_main.json results/test_final_newroom.json results/test_final_ablation.json
```

```bash
.venv/Scripts/python -m memlab.eval.bench --sizes 300,1000,3000,10000
```

```bash
.venv/Scripts/python -m memlab.eval.timeeval test
```

API를 새로 부르며 처음부터 돌리려면 `results/run_final.sh`(키 환경변수 필요, 순차 실행).

결과 JSON은 `results/`에 저장됩니다. 비용 원장은 `results/cost_ledger.jsonl`.

## 4. 구조

```
memlab/
  engine.py      기억 부품 본체 (ingest/recall/통제/계기/조회)
  store.py       SQLite 원본 저장소
  policy.py      공개 범위 규칙 (순수 함수)
  extract.py     추출 프롬프트·스키마
  index.py       형태소 BM25 + 의미 검색 + RRF
  rerank.py      교차 인코더 관련성 관문
  embed.py       임베딩 (bge-m3 / e5 / OpenAI / 해시)
  frame.py       롤플레이 장면 단서
  timeparse.py   한국어 상대 시간 규칙 해석기
  textnorm.py    정규화·토크나이저·키 지문
  llm.py         다중 공급자 라우터·캐시·비용 원장·예산 차단
  baselines/     비교 대상 B0~B3
  eval/          데이터 검증·고정·실행·채점·지연 측정
data/            합성 한국어 평가 데이터 (고정)
```

## 5. 라이선스

MIT. 외부 프로젝트 코드·프롬프트는 쓰지 않았습니다(eros-engine은 AGPL이라 원리만 참고, Mem0식 비교 대상도 자체 프롬프트).
