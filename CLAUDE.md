# memory-lab — 세션 인수인계

동반자 AI의 **기억 부품**(무엇을 기억하고, 언제 꺼내고, 무엇은 절대 꺼내지 않을지)을 설계·구현하고 단순한 방식들과 비교 실험한 저장소다. 2026-11-10에 1차 완료했고, 개선은 진행하면서 맞춘다.

## 먼저 볼 것

| 무엇 | 어디 |
|---|---|
| 최종 보고 (처음 읽는 사람용) | https://claude.ai/artifact/2PTZZcd74aaaRsvXum6EuA (비공개, 원본 `docs/_artifacts/`) |
| 결과·요구사항별 판정·다음 할 일 | `docs/05-results.md` |
| 설계 / 접점 계약 | `docs/03-design.md`, `docs/04-interfaces.md` |
| 기존 사람 설계와의 차이 | `docs/06-vs-human-design.md` |
| 연구 과정 (실패와 수정) | `docs/07-research-log.md` |
| 재현 명령 | `README.md` |
| 다른 사람에게 공유할 때 (RAG 응용, 검증 절차) | `docs/09-rag-guide.md`, `docs/10-validation-playbook.md`, `examples/` |

## 핵심 결과 (고정 test 셋, 질문 402개)

| 방식 | 회상률 | 누설률 | 정답 없음 판정 |
|---|---|---|---|
| 제안 방식 (`P`) | 82.4% | 8.2% | 62.5% |
| 기억만 (`B3`, 기존 설계형) | 79.2% | 9.5% | 79.2% |
| 흔한 추출 (`B2`, Mem0식) | 77.6% | 76.2% | 0% |

- **충족:** 구조로 보장한 항목. 관계 간 누설 0, 지운 원본 재등장 0, 장면 밖 노출 0, 잠금, 근거 연결.
- **미충족:**
  - 정정 후 옛 값 17%
  - 가정→사실 16%
  - 다시 말한 내용 재생성 5/24
  - 모름 판정 63%
  - 기억 약 1,170개에서 회상 73%
  - 3,000건 회상 p95 155ms (목표 150)
- **다음 할 일** (효과 큰 순, 자세히는 05-results 끝):
  1. 교차 인코더 문턱 재조정
  2. 정정 확인 보강
  3. 정책 판정 캐시로 규모 대응
  4. 재생성 지문 문턱 조정
  5. 키워드 토크나이저를 글자 3-gram으로

## 작업 규칙

- **API 키:** 환경변수로만 받는다(`OPENAI_API_KEY`, `GEMINI_API_KEY`). 키 파일은 상위 `AI Chat/` 루트에 평문으로 있다. **절대 커밋하거나 코드·문서·로그에 쓰지 않는다.**
- **비용:**
  - 저가 모델부터 쓴다. 기본은 Gemini flash-lite 무료 → `gpt-5.4-nano`.
  - 무료 한도가 막히면 `MEMLAB_PROVIDERS=gpt-5.4-nano`로 한 공급자만 쓰고, 순차로 실행한다.
  - 누적 상한은 `MEMLAB_BUDGET_USD`(기본 30)이고, 원장은 `results/cost_ledger*.jsonl`이다. 지금까지 $13.43을 썼다.
- **재현:**
  - `bash results/replay_final.sh`는 저장된 AI 응답(`cache/llm/`)만으로 최종 숫자를 다시 계산한다. 비용 0.
  - 설정만 바꾼 비교는 `--offline`으로 돌린다.
- **정답 고정:** `data/`는 실험 전에 잠갔다(`data/MANIFEST.json`, `python -m memlab.eval.freeze verify`). 바꾸려면 새 버전(v2)을 만들고 이유를 남긴다.
- **test 셋 내용은 보지 않는다.** 실패 분석과 조정은 `data/scenarios/dev/`로만 한다(`python -m memlab.eval.debug s01 P`).
- **GPU:** `.venv`(CUDA torch)를 쓴다. 시스템 Python의 torch는 CPU 전용이라 교차 인코더가 느리다.
- **테스트:** `.venv/Scripts/python -m pytest -q` (64개, API 불필요).
- **캐릭터 설정 대조 (MW-19):** `set_persona` / `recheck_persona` (2026-11-22, `docs/04-interfaces.md` 4.5). 측정은 `companion-proto/eval/persona/self_memory_eval.py`.
- **커밋:** Conventional Commits, 한국어. `Co-Authored-By: Claude` 줄은 넣지 않는다. 원격은 `origin` = `github.com/ProjectVG/memory`(비공개).
- **상위 작업 공간:** `AI Chat/docs/`는 다른 담당이 관리하는 요구사항 문서이므로 함부로 고치지 않는다. 판단 기준은 `docs/product/companion-ai-prd.md`(PRD v0.7)가 우선이다.
