# memlab — 한국어 대화용 장기 기억 엔진

AI 캐릭터와 사용자가 나눈 대화에서 **사용자에 대한 기억을 만들고, 필요할 때 꺼내고, 꺼내면 안 되는 것은 막는** 파이썬 라이브러리입니다.

며칠 뒤 사용자가 "나 그때 말한 면접 붙었어!"라고 하면, 어떤 면접이었는지 찾아 답변 프롬프트에 넣어 줍니다. 반대로 정정하기 전의 옛 정보, 롤플레이 속 설정, 다른 캐릭터에게 한 말, 사용자가 지워 달라고 한 내용은 꺼내지 않습니다.

## 무엇을 해 주나

- **대화에서 기억을 뽑는다.** LLM이 "사용자는 9월 25일에 카카오 면접이 있다" 같은 한 줄 기억을 원문 인용과 함께 제안합니다. 인용이 원문에 실제로 있는지는 코드가 확인해서, 모델이 지어낸 기억은 버립니다.
- **질문에 맞는 기억을 꺼낸다.** 키워드 검색과 의미 검색을 함께 쓰고, "이 기억이 답에 도움이 되나"를 따로 판정합니다. 관련 기억이 없으면 "없음"이라고 알려 줘서 답변이 아는 척하지 않게 합니다.
- **꺼내면 안 되는 것은 구조로 막는다.** 다른 캐릭터와의 대화, 롤플레이 장면 속 설정, 정정 전 옛 값, 기한이 지난 일은 점수를 매기기 전에 후보에서 뺍니다.
- **사용자가 기억을 관리할 수 있다.** 보기, 고치기, 잠그기, 잊기, 영구 삭제를 지원합니다. 잊은 내용은 다른 말로 다시 해도 다시 기억하지 않습니다.
- **날짜를 이해한다.** "다음 주 금요일", "모레" 같은 한국어 상대 시간을 실제 날짜로 바꿉니다.

## 맞는 경우 / 맞지 않는 경우

| 맞음 | 맞지 않음 |
|---|---|
| 한국어 1:1 대화 서비스(동반자 AI, 캐릭터 챗, 상담 봇)에 장기 기억을 붙이고 싶다 | 영어 위주 서비스 (한국어로만 검증함) |
| 문서 RAG를 만들면서 권한 필터, 인용 검증, "근거 없음" 판정을 참고하고 싶다 | 바로 운영에 넣을 완성품이 필요하다 (아직 연구용 1차 버전) |
| 기억·검색 시스템을 숫자로 비교 검증하는 방법이 필요하다 | 여러 서버가 동시에 쓰는 저장소가 필요하다 (지금은 SQLite 파일 하나) |

## 1분 만에 돌려 보기

Python 3.11 이상이 필요합니다. API 키, GPU, 모델 다운로드 없이 돕니다.

```bash
pip install -e .
```

```bash
python examples/quickstart.py
```

설치할 때 PyTorch가 함께 깔립니다(수백 MB). 예제는 가짜 임베딩과 장난감 추출기를 써서, 위의 동작 다섯 가지를 차례로 보여 줍니다.

## 내 서비스에 붙이기

대화 한 턴마다 `ingest`, 답변을 만들기 전에 `recall`을 부릅니다.

```python
from memlab.embed import make_embedder
from memlab.engine import MemoryEngine
from memlab.llm import LLM
from memlab.rerank import Reranker
from memlab.store import Store

memory = MemoryEngine(Store("memory.db"), LLM(), make_embedder("bge-m3", "cache"), reranker=Reranker())

# 1) 대화 한 턴을 기록한다 (사용자 말, 캐릭터 말 모두)
memory.ingest({"id": "m1", "user_id": "u1", "character_id": "c1",
               "ts": "2026-09-18T21:00:00+09:00", "speaker": "user",
               "text": "나 다음 주 금요일에 카카오 면접 있어"})

# 2) 기억으로 정리한다 (LLM 호출. 서비스에서는 백그라운드로 돌린다)
memory.process_pending()

# 3) 답변 전에 관련 기억을 꺼낸다
r = memory.recall({"user_id": "u1", "character_id": "c1",
                   "text": "나 그때 말한 면접 붙었어!", "now": "2026-09-27T20:00:00+09:00"})
r["has_relevant"]   # 이 질문과 관련된 기억이 있나 (False면 블록 끝에 "[관련 기억] 없음")
r["cards"]          # 기억 목록 (text, quote, when, evidence, sources, section …)
r["text"]           # 답변 프롬프트에 바로 넣을 수 있는 기억 블록
```

`r["text"]`는 이런 모양입니다(예시. 실제 문구는 LLM이 정리한 결과에 따라 다릅니다).

```text
[결과를 기다리는 일]
- [2026-09-25, 2일 전 · 직접 말함] 사용자는 2026-09-25에 카카오 면접이 있다.
[관련 기억] 없음
```

"면접 붙었어"처럼 주제어가 없는 말에도, 결과를 기다리던 일은 질문과 상관없이 따로 나옵니다. 사용자의 호칭이나 꺼리는 것도 이처럼 항상 나옵니다(`[핵심]`).

- **필요한 것:** `GEMINI_API_KEY` 또는 `OPENAI_API_KEY` 환경변수 (기억 정리에 쓰는 LLM). 임베딩(`bge-m3`)과 관련성 판정(`bge-reranker-v2-m3`) 모델은 처음 실행할 때 HuggingFace에서 내려받습니다.
- **GPU:** 있으면 3,000건 기준 회상 p95가 155ms입니다. CPU만 쓰면 관련성 판정 단계가 느립니다.
- **비용:** 기억 정리 1회에 입력 약 2천 토큰입니다. 기본 설정은 Gemini flash-lite(무료 등급)를 먼저 쓰고, 막히면 `gpt-5.4-nano`로 넘어갑니다. 누적 상한은 `MEMLAB_BUDGET_USD`(기본 $30)입니다.
- **사용자 관리 기능:** `list_memories`, `edit`, `lock`, `forget`, `delete`, `export`, `delete_user` 등. 전체 계약은 [docs/04-interfaces.md](docs/04-interfaces.md)에 있습니다.

## 어떻게 동작하나

```mermaid
flowchart LR
  A["대화 한 턴"] --> B["원문 저장<br/>(즉시 검색 가능)"]
  B --> C["LLM이 기억 제안<br/>+ 원문 인용"]
  C --> D{"코드가 검사<br/>인용·화자·가정 여부"}
  D -->|통과| E[("기억")]
  Q["질문"] --> F["금지 대상 제외<br/>다른 관계·장면·옛 값·만료"]
  E --> F
  B --> F
  F --> G["키워드 + 의미 검색"]
  G --> H["답이 되나? 판정"]
  H --> I["기억 블록"]
```

핵심 원칙은 하나입니다. **대화 원문이 원본이고, 기억은 거기서 다시 만들 수 있는 해석입니다. 모델은 제안만 하고, 무엇을 저장하고 누구에게 보여 줄지는 코드가 정합니다.**

예시 하나를 처음부터 끝까지 따라가며 각 단계를 설명한 문서는 [docs/13-how-it-works.md](docs/13-how-it-works.md)입니다. 같은 내용을 그림 위주로 만든 페이지는 [https://projectvg.github.io/memory-system/_artifacts/how-it-works.html](https://projectvg.github.io/memory-system/_artifacts/how-it-works.html)에서 바로 볼 수 있습니다(원본 `docs/_artifacts/how-it-works.html`).

## 얼마나 잘 되나

한국어 합성 대화(가상 사용자 24명, 질문 402개)에서 흔히 쓰는 방식들과 같은 조건으로 비교했습니다.

| 방식 | 필요한 기억을 찾음 ↑ | 꺼내면 안 되는 걸 꺼냄 ↓ | 모르는 걸 "없음"이라 함 ↑ |
|---|---|---|---|
| **memlab** | **82%** | **8%** | 63% |
| 흔한 추출 방식 (Mem0식) | 78% | 76% | 0% |
| 원문 그대로 검색 | 77% | 40% | 0% |
| 최근 대화만 | 69% | 46% | 0% |

**가장 큰 차이는 "꺼내면 안 되는 것"을 막는 데서 납니다.** 찾는 능력은 다른 방식과 비슷합니다.

**아직 부족한 점:**
- 정정한 뒤에도 옛 값이 나오는 경우가 17%입니다.
- "모른다" 판정은 63%에 그칩니다.
- 한 관계에 기억이 약 1,170개 쌓이면 찾는 비율이 73%로 떨어집니다.
- 문턱값은 이 데이터로 맞췄으니, 다른 도메인에서는 다시 재야 합니다.

전체 결과와 한계는 [docs/05-results.md](docs/05-results.md)에 있습니다.

## 문서 RAG에 응용하기

기억 엔진 전체가 아니어도 부품을 따로 쓸 수 있습니다. 테넌트·권한 필터, 한국어 하이브리드 검색, 답변 인용 검증, 상대 시간 해석이 그 예입니다.

```bash
python examples/rag_parts.py
```

어떤 원칙을 옮겨 가고 어떤 코드를 바로 쓸 수 있는지는 [docs/09-rag-guide.md](docs/09-rag-guide.md)에 정리했습니다.

## 더 보기

| 알고 싶은 것 | 문서 |
|---|---|
| 동작 원리 (예시로 따라가기, 그림) | [docs/13-how-it-works.md](docs/13-how-it-works.md), [그림 페이지](https://projectvg.github.io/memory-system/_artifacts/how-it-works.html) |
| 설계 | [docs/03-design.md](docs/03-design.md) |
| API 계약 (입력·출력 형식) | [docs/04-interfaces.md](docs/04-interfaces.md) |
| 결과와 한계 | [docs/05-results.md](docs/05-results.md) |
| 문서 RAG에 응용 | [docs/09-rag-guide.md](docs/09-rag-guide.md) |
| 내 시스템을 같은 방식으로 검증하기 | [docs/10-validation-playbook.md](docs/10-validation-playbook.md) |
| 실험 재현 명령 | [docs/12-reproduce.md](docs/12-reproduce.md) |
| 요구사항 | [docs/08-requirements.md](docs/08-requirements.md) |
| 용어와 ID (D1, MW-03, B3 …) | [docs/11-glossary.md](docs/11-glossary.md) |

어떻게 만들었는지(첫 방향, 데이터 명세, 기존 설계와의 비교, 시행착오)는 [docs/00](docs/00-initial-direction.md)·[01](docs/01-direction.md)·[02](docs/02-dataset-spec.md)·[06](docs/06-vs-human-design.md)·[07](docs/07-research-log.md)에 기록으로 남겨 두었습니다. 쓰는 데 필요하지는 않습니다.

## 개발

```bash
pip install -e ".[test]"
```

```bash
python -m pytest -q
```

테스트 64개가 API 없이 돕니다. 코드 구조와 작업 규칙은 [CLAUDE.md](CLAUDE.md)에 있습니다(AI 도구용이지만 사람이 읽어도 됩니다).

## 라이선스

MIT. 실행 중 내려받는 모델과 패키지는 각자의 라이선스를 따릅니다: `BAAI/bge-m3`(MIT), `BAAI/bge-reranker-v2-m3`(Apache-2.0), `kiwipiepy`·`sentence-transformers`(Apache-2.0).

`data/`는 AI가 쓴 합성 대화이며 실제 사람의 대화가 없습니다.
