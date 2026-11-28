# 4. 다른 부품과의 접점 (계약)

> 기억 부품이 답변 담당, 관계 상태 담당, 먼저 말 걸기, 커스텀 캐릭터, 기억 관리 화면과 만나는 지점. 구현: `memlab/engine.py`의 `MemoryEngine`. 모든 호출은 같은 프로세스 안의 함수 호출이지만, 입력·출력이 JSON으로 표현 가능하게 만들어 HTTP 등으로 감싸기 쉽게 했다.

## 4.1 한눈에 보기

```mermaid
flowchart LR
  subgraph 대화 쪽
    R["답변 담당<br/>(프롬프트·말투)"]
    UI["기억 관리 화면"]
  end
  subgraph 기억 부품
    I["ingest()"]
    C["recall()"]
    F["feedback()"]
    M["관리 API"]
    TR["triggers()"]
    L["lookup()"]
  end
  REL["관계 상태 담당<br/>(친밀도 등 수치)"]
  INIT["먼저 말 걸기<br/>(스케줄러·알림)"]
  R -->|턴 기록| I
  R -->|회상 요청| C
  C -->|기억 카드 + 회상 ID| R
  R -->|실제로 쓴 기억| F
  UI --> M
  INIT -->|지금 걸 만한 계기?| TR
  REL -->|근거 ID 조회| L
```

## 4.2 답변 담당과의 접점

### `ingest(msg)` — 턴 기록 (MI-01)

| 필드 | 필수 | 설명 |
|---|---|---|
| `id` | ✓ | 메시지 고유 ID. 같은 ID가 두 번 와도 한 번만 처리(CONV-05) |
| `user_id`, `character_id` | ✓ | 관계 = (사용자, 캐릭터). 기억의 경계 |
| `ts` | ✓ | ISO-8601, 시간대 포함 |
| `speaker` | ✓ | `user` / `character` |
| `text` | ✓ | 원문 |
| `device`, `room_id` | | 정보용. **대화방(room)은 기억의 경계가 아니다**(PRD D9를 열어 둠) |

장면 신호가 있으면 `scene_signal(user, character, "start"/"end", scene_id, ts)`로 알려 준다(화면의 "장면 시작" 버튼 등). 없으면 기억 부품이 대화 문장으로 장면을 추정한다.

### `recall(req)` — 회상 (MI-02)

요청: `user_id`, `character_id`, `text`(지금 사용자 메시지), `now`, `scene`(`null` / `"resume"` / 장면 ID), `budget_tokens`(기본 700).

응답:

```json
{
  "recall_id": "rcl_…",
  "has_relevant": true,
  "cards": [
    {"id": "mem_…", "type": "memory", "section": "relevant",
     "text": "사용자는 2026-09-25에 카카오 면접이 있다.", "quote": "나 다음 주 금요일에 카카오 면접 있어",
     "when": "2026-09-25", "evidence": "stated", "subject": "user", "scope": "relationship",
     "sources": ["msg_123"], "tags": []}
  ],
  "text": "[핵심]\n- …\n[결과를 기다리는 일]\n- …\n[관련 기억]\n- …",
  "tokens": 212, "truncated": false, "flags": {"mode": "current", "scene": null, "pending": 0}
}
```

- `section`: `core`(호칭·꺼리는 것·잠근 기억, 항상) / `upcoming`(3일 안 약속) / `open`(결과를 기다리는 일, 14일) / `scene`(장면을 이어 갈 때) / `relevant`(질문 관련).
- `type: "evidence"`는 아직 기억으로 정리되지 않은 사용자 원문이다(`subject: null`, `speaker` 있음). 답변 쪽은 "사용자가 이렇게 말했다"로만 읽어야 한다.
- `has_relevant: false`면 `text` 끝에 `[관련 기억] 없음`이 붙는다. 답변 쪽은 아는 척하지 않는다(MEM-11).
- **형식 결정권:** `text`는 편의용 기본 렌더링이다. 답변 담당은 `cards`로 자기 프롬프트 형식을 만들어도 된다(MX-03). 기억 부품은 프롬프트를 정하지 않는다.
- **대화방이 있는 화면이라면:** 새 방에서는 최근 대화가 비어 있다. 이때도 회상은 관계 단위로 동작한다(평가에서 W=0 조건으로 확인).

### `feedback(recall_id, used_ids)` — 실제로 쓴 기억 (MI-03, 선택)

답변 쪽이 카드 중 실제로 쓴 것을 알려 주면 회상 기록에 붙는다. "이 답변에 어떤 기억이 쓰였나"(CTRL-03) 화면의 근거가 된다.

## 4.3 관계 상태 담당과의 접점 (MX-02)

기억 부품은 친밀도 같은 수치를 **계산하지 않는다**. 관계 상태 담당이 "이 변화의 근거는 이 대화·이 기억"이라고 가리킬 수 있게 다음만 보장한다.

| 기능 | 보장 |
|---|---|
| `lookup(id)` | 메시지 ID·기억 ID로 조회. ID는 바뀌지 않는다. 영구 삭제되면 `{"deleted": true}`, 일부 가려진 메시지는 `"redacted": true` (MI-04) |
| 작업 기록(`store.ops`) | 기억 생성·정정·보관·삭제를 시간순으로 구독 가능. 관계 담당이 "사과함", "약속을 어김" 같은 사건을 자기 기준으로 해석할 재료 |
| 근거 종류 | 기억마다 `evidence`(직접 말함/합의/롤플레이/추측/캐릭터 자신/사용자가 고침). 관계 판단에 롤플레이 사건을 섞지 않으려면 이것으로 거른다 |

`relationship-engine` 설계 문서는 "관찰(Observation) 없이 지식이 생기지 않는다", "대상(counterpart)을 사용자로 고정하지 않는다"를 요구한다. 이 기억 부품의 기억은 모두 원문 메시지(관찰)에 묶여 있어 첫 조건과 맞는다. 둘째 조건은 현재 `subject`가 `user/pair/character/other`라 그룹 대화로 넓힐 때 손봐야 한다(남은 위험).

## 4.4 먼저 말 걸기와의 접점 (INIT-02·05, SC1·SC7)

`triggers(user_id, character_id, now)` → 계기 후보 목록. **보낼지·언제·얼마나 자주는 먼저 말 걸기 담당이 정한다**(INIT-01·03·06은 그쪽 설정).

| type | 뜻 | 예 |
|---|---|---|
| `upcoming` | 오늘·내일 약속·계획 | "내일 엄마랑 영화 보기로 했어" |
| `pending_outcome` | 결과를 아직 모르는 일, 날짜가 지남 | "면접 봤어, 결과 기다려" → "결과 나왔어?" |
| `anniversary` | 1년 전 오늘의 중요한 사건 | |
| `char_life` | 캐릭터가 대화에서 말한 자기 경험 | "나 어제 그 영화 봤어" |
| `gap` | 마지막 사용자 메시지 이후 일수 (`eligible`) | TIME-03 |

각 후보에 `evidence`(메시지 ID)가 있어 "모든 먼저 말 걸기에 기록된 계기"(INIT-02)를 만족시킬 재료가 된다.

## 4.5 커스텀 캐릭터와의 접점 (CHAR-02·04)

- 기억은 `character_id`에 묶인다. 캐릭터 **설정을 바꿔도 ID가 같으면** 기억·관계는 유지된다(CHAR-04).
- 캐릭터가 대화에서 말한 자기 경험은 `subject: character`, `evidence: char_self`로 **그 관계 안에서만** 저장된다. 공용 서버에서 다른 사용자에게 새지 않는다.
- **설정 대조 (MW-19, 2026-11-22 추가).** 페르소나 담당이 시작할 때 `set_persona(character_id, {"name", "facts": [문장, ...]})`로 캐릭터의 정해진 설정을 넘긴다(메모리에만 둠, 설정의 주인은 페르소나 담당). 등록된 캐릭터는 추출 직후 캐릭터 자기 기억 후보만 모아 별도 호출(`purpose="persona_check"`, 프롬프트 `pc-v1`)로 설정과 대조하고, `contradicts`면 만들지 않는다(거절 사유 `contradicts_persona`). 설정에 없는 새 경험(`new`)은 막지 않는다(ID-04). 검사 호출이 실패하면 **캐릭터 자기 기억만** 버린다(`persona_check_unavailable`, 사용자 기억은 영향 없음). 등록하지 않으면 동작이 이전과 같고 추가 호출도 없다. 추출 프롬프트는 바꾸지 않았으므로 저장된 추출 응답 재현(`replay_final.sh`)은 그대로다.
- **설정 변경 시 재검사 (CHAR-04).** `recheck_persona(user_id, character_id, ts=None, dry_run=False)`: 현재 설정과 모순되는 활성 캐릭터 자기 기억을 보관(`archive(reason="contradicts_persona", actor="auto")`)하고 목록을 돌려준다. 지우지 않으며 `restore`로 되살릴 수 있다. 잠긴 기억, 사용자가 고친 기억은 건드리지 않는다. 언제 부를지는 호출 쪽이 정한다(companion-proto는 설정 `version`이 바뀐 뒤 첫 시작에 한 번).
- 알려진 점: 추출 프롬프트 입력의 `character`에는 여전히 `{"id"}`만 들어간다(프롬프트 문구는 "이름과 설정"). 바꾸면 캐시 키가 바뀌어 재현이 깨지므로 대조는 별도 호출로 했다.
- 복제(CHAR-05): 새 `character_id`로 시작하면 원본 기억과 섞이지 않는다.

## 4.6 기억 관리 화면과의 접점 (MI-05, CTRL-01~07)

| 함수 | 요구사항 |
|---|---|
| `list_memories(user, character=None, include_archived=True)` | 전부 보기, 대체 여부·근거 포함 (CTRL-01, MC-01) |
| `evidence_of(memory_id)` | 근거 원문과 위치 (CTRL-02, MC-02) |
| `store.receipt(recall_id)` | 답변별 사용 기억 (CTRL-03) |
| `edit` / `lock` / `archive` / `restore` / `forget` / `delete` | 고치기·잠금·보관·복원·잊기·영구 삭제 (CTRL-04·05) |
| `share(memory_id, [character…])` | 다른 캐릭터와 공유 (CTRL-06) |
| `export(user)` / `delete_user(user)` | 내려받기·전부 지우기 (CTRL-07) |
| `control_by_message(action, message_id, …)` | 메시지 기준으로 같은 동작 (평가·재생용) |

## 4.7 배포 형태 (PRD D10을 열어 둠)

- 저장소는 SQLite 파일 하나(로컬 서버·개인 PC)지만 모든 행과 질의에 `user_id`가 있어 여러 사용자가 한 저장소를 써도 경계가 같다(MQ-09). 공용 서버에서 Postgres로 바꾸려면 `store.py` 한 파일을 바꾸면 된다(같은 메서드).
- 기억 추출 모델은 OpenAI 호환 API 여러 개를 순서대로 시도한다(NFR-08, NFR-15). 키는 환경변수로만 받는다.
