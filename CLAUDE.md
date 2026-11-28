# memlab — AI용 저장소 안내

한국어 1:1 대화(사용자 ↔ AI 캐릭터)용 장기 기억 엔진이다. 대화에서 기억을 뽑고(`ingest` → `process_pending`), 질문에 맞게 꺼내고(`recall`), 꺼내면 안 되는 것을 막는다. Python 3.11+, SQLite, LLM은 OpenAI 호환 API, 임베딩은 bge-m3, 재정렬은 bge-reranker-v2-m3.

사람용 소개는 `README.md`. 용어·ID(D1, MW-03, CTRL-04, B3, W=6)가 막히면 `docs/11-glossary.md`.

## 핵심 원칙 (코드를 바꿔도 지킬 것)

1. **원문이 원본, 기억은 파생물.** `messages`·`ops`·`suppression`·`user_keys`만 원본이다. `claims`, 색인, 임베딩, LLM 캐시는 원문에서 다시 만들 수 있어야 한다.
2. **모델은 제안, 코드가 결정.** LLM 출력은 `_apply_memory`에서 코드 검사(인용 대조, 화자-주체, modality, 자격 정보, 억제 지문)를 통과해야 저장된다. 지시문만으로 막으려 하지 말 것.
3. **"절대 안 됨"은 점수 전에 거른다.** 관계·장면·정정·만료·보관·잊기는 `policy.py`가 후보 집합에서 뺀다. 점수 깎기로 바꾸면 누설이 8% → 40%로 늘었다(`P-soft`).
4. **ID와 순서는 결정적.** 기억 ID는 내용에서 만들고, 동점은 ID로 정렬한다. 이게 깨지면 저장된 LLM 응답으로 재현이 안 되고 비용이 다시 든다.

## 코드 지도

| 파일 | 책임 | 먼저 볼 곳 |
|---|---|---|
| `memlab/engine.py` | 본체. `MemoryEngine`과 `Config`(문턱·스위치 전부) | 구역 주석 `# ===== ingest / extraction / policy helpers / recall / user control / proactive triggers` |
| `memlab/store.py` | SQLite 표 10개(`messages`, `claims`, `claim_sources`, `supersedes`, `ops`, `suppression`, `user_keys`, `scenes`, `frame_state`, `receipts`). 모든 질의에 `user_id` | `SCHEMA` |
| `memlab/policy.py` | 보이는 기억·원문 판정. 순수 함수 | `claim_visible`, `evidence_visible` |
| `memlab/extract.py` | 추출 프롬프트(`SYSTEM`), 출력 스키마(`SCHEMA`), 캐릭터 설정 검사 프롬프트 | `PROMPT_VERSION` |
| `memlab/index.py` | `SearchIndex`: `user_id`별 BM25(kiwi/char3/char2) + 의미 검색 + RRF, `allowed` 집합 안에서만 | `search` |
| `memlab/rerank.py` | 교차 인코더 관련성 관문 | `Reranker.score` |
| `memlab/llm.py` | 공급자 순환, 응답 캐시(`cache/llm/`), 비용 원장, 예산 차단, 테스트용 `FakeLLM` | `LLM.call_json`, `LLM.key` |
| `memlab/embed.py` | 임베딩 (`bge-m3` / `e5` / `openai` / `hash`), 디스크 캐시 | `make_embedder` |
| `memlab/textnorm.py` | 정규화, 토크나이저, 인용 위치(`quote_in`), HMAC 지문, 자격 정보 패턴 | |
| `memlab/timeparse.py` | 한국어 상대 시간 → 날짜 (한 주는 월요일 시작) | `resolve`, `find` |
| `memlab/frame.py` | 롤플레이 장면 시작·끝 단서 | |
| `memlab/baselines/systems.py` | 비교 대상 B0~B3 (같은 어댑터 인터페이스) | 파일 첫 docstring |
| `memlab/eval/` | 데이터 검증·고정(`freeze`), 실행(`run`, 변형 표 `VARIANTS`), 채점(`score`), 표(`report`), 지연(`bench`), 디버그(`debug`) | |
| `tests/` | `test_engine.py`(요구사항 ID별, 가짜 LLM), `test_properties.py`(무작위 불변식: 누설·잔여 0), `test_persona_check.py`, `test_timeparse.py`, 공용 하니스 `conftest.py` | |
| `examples/` | `quickstart.py`(오프라인 데모), `rag_parts.py`(문서 RAG 부품) | |
| `data/` | 합성 평가 데이터. **고정본** | `MANIFEST.json` |
| `cache/llm/` | 저장된 LLM 응답. 비용 0 재현용 | |
| `results/` | 결과 JSON, 로그, 비용 원장, `replay_final.sh`, `run_final.sh` | |

## 흐름

- **쓰기:** `ingest(msg)`는 원문을 저장하고 바로 색인한다(증거 층, 모델 없음). 같은 `id`는 무시한다. `process_pending()`은 미처리 메시지를 관계별 12개씩 `_extract_segment` → LLM → `_apply_memory`(검사 후 저장, 정정 시 `supersedes`)로 넘긴다. LLM이 실패하면 메시지는 미처리로 남는다.
- **읽기:** `recall(req)`는 `_visible_sets`(정책) → 질의 확장(최근 30분 사용자 말 2개) → `SearchIndex.search` → 문턱(`dense_floor`, `bm25_floor`) → 재정렬 관문(`rerank_floor`) → 구역별 카드 조립(`core`/`upcoming`/`open`/`scene`/`relevant`, 토큰 예산) 순서다. `has_relevant`는 `relevant` 구역만 본다.
- **통제:** `edit`, `lock`, `archive`, `restore`, `share`, `forget`, `delete`, `delete_message_evidence`, `control_by_message`, `export`, `delete_user`. 영구 삭제는 원문 인용 구간·색인·임베딩·LLM 캐시까지 지운다.
- **기타:** `set_persona` / `recheck_persona`(캐릭터 설정과 어긋난 캐릭터 자기 기억 정리), `triggers`(먼저 말 걸기 계기), `list_memories`, `evidence_of`, `lookup`.
- 입출력 계약 전체는 `docs/04-interfaces.md`.

## 명령

처음 한 번 (패키지로 설치해야 `examples/`와 `python -m memlab…`이 import된다):

```bash
pip install -e ".[test]"
```

테스트 (API·GPU 불필요, 64개, 약 10초):

```bash
python -m pytest -q
```

데모:

```bash
python examples/quickstart.py
```

데이터 고정 확인 (출력 `9a125a47…`):

```bash
python -m memlab.eval.freeze verify
```

dev 시나리오 하나 자세히 보기:

```bash
python -m memlab.eval.debug s01 P
```

저장된 응답만으로 최종 숫자 재계산 (비용 0, 오래 걸림):

```bash
bash results/replay_final.sh
```

시스템 Python에 의존성이 깔려 있다(torch는 CPU 전용). GPU로 지연을 재려면 `docs/12-reproduce.md`대로 `.venv`를 만든다.

## 하지 말 것

- **API 키를 코드·문서·로그·커밋에 쓰지 않는다.** 환경변수(`GEMINI_API_KEY`, `OPENAI_API_KEY`)로만 받는다. 키 파일은 이 저장소 밖 상위 폴더에 있다.
- **`data/`를 고치지 않는다.** 고정본이라 해시가 바뀌면 평가기가 실행을 거부한다. 바꿔야 하면 v2를 새로 만들고 이유를 남긴다.
- **`data/scenarios/test/` 내용을 읽고 튜닝하지 않는다.** 실패 분석과 문턱 조정은 `dev/`로만 한다.
- **`extract.py`의 프롬프트나 스키마를 바꾸면 `PROMPT_VERSION`을 올린다.** 캐시 키에 들어가므로, 안 올리면 옛 응답이 새 프롬프트 결과로 잘못 쓰인다. 올리면 재현에 LLM 호출(비용)이 다시 든다. 사용자에게 먼저 말한다.
- **LLM을 새로 부르는 실험은 비용이 든다.** 기본 상한 `MEMLAB_BUDGET_USD=30`, 지금까지 $13.43. 설정만 바꾼 비교는 `--offline`으로 돌린다. 싼 모델부터 쓴다(Gemini flash-lite 무료 → `gpt-5.4-nano`).
- **공개 API(`MemoryEngine` 메서드, `recall` 응답 모양)를 바꾸면 `../companion-proto`가 깨진다.** 그쪽이 이 저장소를 editable로 설치해 `app/memory.py`에서 쓴다.

## 자주 하는 작업

| 하려는 것 | 고칠 곳 |
|---|---|
| 문턱·스위치 조정 | `engine.py` `Config`. 값은 dev로 정한다. 문턱을 잰 입력과 운영 입력(확장 질의인지)을 같게 |
| 기억 필드 추가 | `extract.py` `SCHEMA`·`SYSTEM`(+`PROMPT_VERSION`), `store.py` `claims`, `_apply_memory`, 필요하면 `policy.py` |
| 새 비교 변형 | `eval/run.py` `VARIANTS`에 `Config` 덮어쓰기 한 줄 |
| 새 비교 대상 | `baselines/systems.py`에 어댑터, `eval/run.py` `make_system` |
| 저장소를 Postgres로 | `store.py`만 바꾼다 (엔진은 `Store` 메서드만 씀) |

## 현재 상태

- 1차 완료 2026-11-10, 캐릭터 설정 대조(MW-19) 2026-11-22.
- test 결과(질문 402개): 회상 82.4%, 누설 8.2%, "없음" 판정 62.5%. 자세히는 `docs/05-results.md`.
- 미충족: 정정 후 옛 값 17%, 가정→사실 16%, 다시 말한 내용 재생성 5/24, "없음" 판정 63%, 기억 약 1,170개에서 회상 73%, 3,000건 회상 p95 155ms(목표 150).
- 다음 할 일 (효과 큰 순): 교차 인코더 문턱 재조정 → 정정 확인 보강 → 정책 판정 캐시(규모) → 재생성 지문 문턱 → 키워드 토크나이저를 char3로 (단, 두 글자 단어를 놓침: `docs/09-rag-guide.md` ④).

## 문서

`13-how-it-works`(동작 원리, 그림 페이지 `_artifacts/how-it-works.html`), `03-design`(설계), `04-interfaces`(계약), `05-results`(결과), `08-requirements`(요구사항 MW·MR·ML·MC·MI·MQ), `09-rag-guide`, `10-validation-playbook`, `11-glossary`, `12-reproduce`. `00`·`01`·`02`·`06`·`07`은 만든 과정의 기록이라 작업에 꼭 필요하지 않다.

## 커밋

Conventional Commits, 한국어 요약. `Co-Authored-By: Claude` 줄은 넣지 않는다. 원격은 `origin` = `github.com/ProjectVG/memory-system`(공개). GitHub Pages가 `main`의 `docs/`를 서빙한다(https://projectvg.github.io/memory-system/_artifacts/how-it-works.html). `docs/.nojekyll`을 지우면 `_artifacts/`가 배포에서 빠진다. 상위 작업 공간 `../docs/`는 다른 담당 문서라 여기서 고치지 않는다. 제품 기준은 상위 작업 공간의 `../docs/product/companion-ai-prd.md`(PRD v0.7, 이 저장소에 없음).
