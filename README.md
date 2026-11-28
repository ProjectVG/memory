# memory-lab — 동반자 AI 기억 시스템

캐릭터와 1:1로 대화하는 동반자 AI의 **기억 부품**(무엇을 기억하고, 언제 꺼내고, 무엇은 절대 꺼내지 않을지)을 설계·구현하고, 단순한 방식들과 같은 데이터·같은 채점으로 비교 실험한 저장소입니다. 대상 언어는 한국어입니다.

**한 문장 설계:** 대화 기록이 원본이고, 기억은 그 위에 다시 만들 수 있는 해석이다. 모델은 해석을 제안만 하고, 무엇을 저장하고 누구에게 보여 줄지는 코드가 정한다.

## 처음 읽는다면

| 하려는 일 | 먼저 볼 것 |
|---|---|
| 돌려 보기 (API 키·GPU 없이 1분) | [examples/quickstart.py](examples/quickstart.py) → 아래 [0. 빠른 시작](#0-빠른-시작) |
| 이 설계를 **문서 RAG**에 응용하기 | [docs/09-rag-guide.md](docs/09-rag-guide.md), [examples/rag_parts.py](examples/rag_parts.py) |
| 내 RAG·기억 시스템을 **같은 방식으로 검증**하기 | [docs/10-validation-playbook.md](docs/10-validation-playbook.md) |
| 설계와 접점 계약 | [docs/03-design.md](docs/03-design.md), [docs/04-interfaces.md](docs/04-interfaces.md) |
| 숫자와 한계 | [docs/05-results.md](docs/05-results.md) |
| 모르는 용어·ID (D1, MW-03, CTRL-04, W=6, B3 …) | [docs/11-glossary.md](docs/11-glossary.md) |

## 문서

판단 기준은 기억 부품 요구사항 v0.1입니다([docs/08-requirements.md](docs/08-requirements.md)). 그 위의 제품 요구사항(PRD v0.7)은 이 저장소에 없으며, 문서에 나오는 `MEM-`, `CTRL-`, `RP-`, `NFR-` 같은 ID가 그 PRD를 가리킵니다. 각 ID의 한 줄 요약은 [docs/11-glossary.md](docs/11-glossary.md) 11.6절에 있습니다.

00~07은 만든 순서대로 쌓인 기록이라 처음부터 읽을 필요는 없습니다. 위 "처음 읽는다면" 표에서 목적에 맞는 문서로 바로 가세요.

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
| [docs/08-requirements.md](docs/08-requirements.md) | 기억 부품 요구사항 v0.1 (ID: MW·MR·ML·MC·MI·MQ) |
| [docs/09-rag-guide.md](docs/09-rag-guide.md) | RAG에 적용하는 법: 옮겨 갈 원칙, 바로 쓸 코드, 옮겨 가지 않는 것 |
| [docs/10-validation-playbook.md](docs/10-validation-playbook.md) | 검증 절차: 요구사항 ID → 데이터 고정 → 비교 대상 → dev/test 분리 → 재현 |
| [docs/11-glossary.md](docs/11-glossary.md) | 용어, 비교 대상 이름, 설계 결정 ID, 요구사항·PRD ID |
| [docs/_artifacts/memory-report.html](docs/_artifacts/memory-report.html) | 최종 보고 페이지 (`python docs/_artifacts/build_report.py`로 결과 JSON에서 생성) |

## 결과 한눈에 (고정 test 셋, 질문 402개)

| 방식 | 회상률 | 누설률 | 정답 없음 판정 |
|---|---|---|---|
| **제안 방식** | **82.4%** | **8.2%** | 62.5% |
| 기억만 (기존 설계형) | 79.2% | 9.5% | 79.2% |
| 흔한 추출 (Mem0식) | 77.6% | 76.2% | 0% |
| 원문 검색 | 76.7% | 39.5% | 0% |
| 최근 대화만 | 69.0% | 46.3% | 0% |

- **회상률:** 정답 근거를 담은 기억이 나온 질문의 비율 (높을수록 좋음)
- **누설률:** 나오면 안 되는 기억(정정 전 옛 값, 롤플레이 속 설정, 다른 캐릭터와의 대화, 지운 내용)이 나온 질문의 비율 (낮을수록 좋음)
- **정답 없음 판정:** 한 번도 말한 적 없는 것을 물었을 때 "관련 기억 없음"이라고 한 비율 (높을수록 좋음)

요구사항 충족 여부와 한계는 [docs/05-results.md](docs/05-results.md). 총 API 비용 $13.43. 모르는 용어나 ID는 [docs/11-glossary.md](docs/11-glossary.md).

**한계 먼저:** 한국어 합성 대화 한 종류로만 쟀습니다. 정정 후 옛 값이 나오는 비율 17%, "모름" 판정 63%, 기억 약 1,170개에서 회상 73%는 목표에 못 미칩니다. 문턱값은 이 데이터의 dev로 정했으니 다른 도메인에서는 다시 재야 합니다.

## 0. 빠른 시작

Python 3.11 이상. 예제 실행에는 API 키·GPU·모델 다운로드가 필요 없습니다(해시 임베딩 + 장난감 추출기). 다만 설치 때 `sentence-transformers`를 통해 PyTorch가 함께 설치됩니다(수백 MB).

```bash
pip install -e .
```

```bash
python examples/quickstart.py
```

원문이 추출 전에도 검색되는 것, 원문에 없는 인용을 코드가 거부하는 것, 다른 관계로 새지 않는 것, 관련 기억이 없으면 `has_relevant=False`인 것, 잊은 기억이 다시 나오지 않는 것을 차례로 보여 줍니다. 실제 모델 구성은 `--real`(bge-m3 + bge-reranker + LLM 추출, `GEMINI_API_KEY` 또는 `OPENAI_API_KEY` 필요)입니다.

문서 RAG에 부품만 쓰는 예시(테넌트·권한 필터, 인용 검증, 상대 시간 → 날짜 범위):

```bash
python examples/rag_parts.py
```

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
examples/        빠른 시작(quickstart.py), 문서 RAG 부품 예시(rag_parts.py)
```

## 5. 라이선스

MIT. 외부 프로젝트 코드·프롬프트는 쓰지 않았습니다(eros-engine은 AGPL이라 원리만 참고, Mem0식 비교 대상도 자체 프롬프트).

실행 시 내려받거나 설치하는 것의 라이선스는 각자 따릅니다.

| 대상 | 라이선스 |
|---|---|
| `BAAI/bge-m3` (의미 검색 임베딩) | MIT |
| `BAAI/bge-reranker-v2-m3` (관련성 관문) | Apache-2.0 |
| `kiwipiepy` (형태소 분석), `sentence-transformers` | Apache-2.0 |

`data/`는 Claude 에이전트가 쓴 합성 대화이며 실제 사람의 대화를 포함하지 않습니다. `cache/llm/`은 그 합성 대화에 대한 추출 모델(Gemini flash-lite, gpt-5.4-nano)의 응답으로, 비용 없는 재현용입니다. test 셋을 이 저장소에 함께 두었으므로, 이 저장소를 보고 만든 시스템에는 이 test 셋이 더 이상 "보지 않은 데이터"가 아닙니다. 공정한 비교가 필요하면 [docs/02-dataset-spec.md](docs/02-dataset-spec.md) 명세로 새 test 셋을 만드세요.
