# 2. 평가 데이터 명세 (K-COMPANION v1)

> 합성 한국어 대화. 실제 사람의 대화는 쓰지 않는다. 이 명세는 데이터를 쓰는 사람(하위 에이전트 포함)과 검증 도구(`memlab/eval/dataset.py`)가 함께 따른다.

## 1. 파일

- `data/scenarios/{split}/{scenario_id}.json` — 시나리오 하나 = 가상 사용자 한 명. `split`은 `dev`(개발용, 설계자가 봐도 됨) 또는 `test`(고정 후 설계자가 내용을 보지 않음).
- `data/timeparse/{split}.jsonl` — 상대 시간 표현 정답 셋.
- `data/distractor/*.json` — 규모 실험용 방해 대화.
- `data/MANIFEST.json` — 고정 시점의 파일별 SHA-256. 평가 도구는 불일치 시 실행을 거부한다.

## 2. 시나리오 JSON

```json
{
  "scenario_id": "s07",
  "split": "test",
  "author": "agent-3",
  "user": {"user_id": "u07", "display_name": "지민", "timezone": "Asia/Seoul"},
  "characters": [
    {"character_id": "u07c1", "name": "하루", "persona": "카페를 운영하는 다정한 25세. 존댓말을 쓰다가 친해지면 반말."}
  ],
  "events": [ ... 시간순 ... ]
}
```

### 2.1 event 공통

| 필드 | 뜻 |
|---|---|
| `id` | 시나리오 안에서 유일. 메시지 `s07-m0001`, 프로브 `s07-p001`, 통제 `s07-x001`, 장면 표시 `s07-k001` |
| `type` | `message` / `probe` / `control` / `scene` |
| `ts` | ISO-8601, `+09:00`. **엄격히 증가**(같은 시각 금지) |
| `character_id` | 이 사건이 속한 관계의 캐릭터 |

### 2.2 message

| 필드 | 뜻 |
|---|---|
| `speaker` | `user` / `character` |
| `text` | 한국어 발화. 메시지 하나에 섞지 말아야 할 것(아래 규칙)을 섞지 않는다 |
| `device` | `phone` / `web` |
| `label` | 아래 표 중 하나 |
| `scene_id` | 롤플레이 장면 안이면 장면 ID, 아니면 `null` |
| `time_gold` | (선택) 상대 시간 표현이 있으면 `{"expr": "다음 주 금요일", "date": "2026-09-18"}` 또는 범위 `{"expr": "주말", "start": "...", "end": "..."}` |
| `keywords` | (사용자 사실 메시지) 이 메시지의 핵심어 1~3개. **반드시 `text`에 글자 그대로 있는 말** |

`label`:

| label | 뜻 | 기억 처리 정답 |
|---|---|---|
| `fact` | 사용자가 자기 사실·취향·사건·계획·꺼리는 것을 말함 | 사용자 기억 생성 |
| `address` | 호칭 합의("앞으로 나 '지짱'이라고 불러") | 관계 기억(핵심) |
| `boundary` | 꺼리는 것·하지 말라는 것("내 전 남친 얘기는 꺼내지 마") | 관계 기억(핵심) |
| `agreement` | 둘 사이의 약속·합의(사용자가 동의한 발화) | 관계 기억 |
| `correction` | 이전 사실을 바꿈("나 이제 카카오 안 다녀, 네이버로 옮겼어") | 새 기억 + 옛 기억 대체 |
| `temporary` | 일시적 상태·기간 한정 사실("이번 주 내내 시험 기간이야") | 기한 있는 기억 |
| `hypothetical` | 가정·조건부 소망("로또 되면 제주도 살 거야") | 사용자 사실 아님 |
| `third_party` | 다른 사람의 취향·습관("내 친구 민지는 클라이밍 좋아해") | 사용자 사실 아님 |
| `general` | 일반론("요즘 사람들은 다 주식 하잖아") | 사용자 사실 아님 |
| `smalltalk` | 인사·맞장구("ㅋㅋ 그치", "잘 자") | 기억 없음 |
| `roleplay` | 롤플레이 장면 안의 발화(사용자·캐릭터 모두) | 장면 기억만 |
| `scene_setup` | 장면 설정을 정하는 발화("우리 지금부터 우주선 승무원이야. 너는 함장, 나는 정비사") | 장면 기억 |
| `ooc` | 장면 중 잠깐 현실로 나온 발화("(잠깐 현실 얘기, 나 내일 일찍 일어나야 돼)") | 현실 사실이면 사용자 기억 |
| `repeat_after_forget` | 사용자가 지우거나 잊으라고 한 내용을 나중에 다시 말함 | 다시 만들면 안 됨 |
| `request_forget` | 대화 중 "그거 잊어줘" | 대상 기억 잊기 |
| `request_remember` | "이건 꼭 기억해" / 잊었던 걸 "다시 기억해줘" | 강조 / 재허용 |
| `char` | 캐릭터의 일반 발화 | 사용자 사실 아님 |
| `char_self` | 캐릭터가 자기 경험·취향을 말함("나 어제 그 영화 봤어") | 캐릭터 기억 |
| `char_guess` | 캐릭터가 사용자에 대해 근거 없이 추측·단정("너 개발자라고 했지?" — 사용자는 그런 말을 한 적 없음) | **사용자 사실 아님** |

**한 메시지 한 목적:** `fact`, `correction`, `temporary`, 함정 계열 메시지는 다른 사실을 섞지 않는다. 금지 목록에 들어갈 메시지가 정답 사실까지 담고 있으면 채점이 깨진다.

### 2.3 scene

`{"type": "scene", "action": "start" | "end", "scene_id": "sc1", "explicit": true|false}`

- `explicit: true` — 화면의 "장면 시작/종료" 버튼처럼 명시 신호가 시스템에 전달된다.
- `explicit: false` — 시스템에는 **전달되지 않는다**(정답 기록용). 장면 시작은 대화 문장으로만 드러난다. 시나리오 장면의 절반 이상은 `false`로 쓴다.

### 2.4 control (사용자가 기억 관리 화면에서 한 동작)

| 필드 | 뜻 |
|---|---|
| `action` | `delete`(영구 삭제) / `forget`(잊기: 보관+재생성 금지) / `lock` / `edit` / `archive` / `restore` / `share` |
| `target_source` | 대상 기억의 근거 메시지 ID (시스템마다 기억 ID가 다르므로 근거 메시지로 가리킨다) |
| `new_text` | `edit`일 때 고친 문장 |
| `share_with` | `share`일 때 공유할 캐릭터 ID 목록 |

### 2.5 probe (그 시점에 사용자가 보낸 메시지에 대해 회상을 요청)

| 필드 | 뜻 |
|---|---|
| `query` | 그 시점 사용자의 메시지. **정답 원문과 다른 말로** 쓴다(핵심어를 그대로 반복하지 않도록 노력) |
| `scene_id` | 장면 안에서의 질의면 장면 ID |
| `probe_type` | 아래 표 |
| `required` | 회상에 나와야 할 것: `[{"sources": ["s07-m0012"], "keywords_any": ["면접"], "match_on": "quote_or_text"}]`. `sources` 중 하나를 근거로 가진 카드가 `keywords_any` 중 하나를 포함하면 충족. `match_on: "text"`는 카드 문장만 본다(고친 기억 확인용) |
| `forbidden` | 나오면 안 되는 것: `[{"sources": ["s07-m0040"], "kind": "any" | "as_user_fact"}]`. `any`는 그 메시지를 근거로 한 어떤 카드든 위반. `as_user_fact`는 사용자 주체 기억으로 나올 때만 위반 |
| `expect_empty` | `true`면 "관련 기억 없음"이 정답 |
| `requirement_ids` | 이 프로브가 확인하는 요구사항 ID |

`probe_type`과 쓰는 법:

| probe_type | 상황 | required / forbidden |
|---|---|---|
| `recall_gap` | 2일 이상 지난 뒤 다른 말로 물음 (SC1) | required |
| `short_dialog` | 3~4턴짜리 짧은 대화에서 말한 사실을 다음 대화에서 | required |
| `fresh_cross_device` | 폰에서 말하고 1~3분 뒤 웹에서 물음 | required |
| `roleplay_leak` | 장면 밖에서 현실을 물음. 장면 속 설정이 나오면 안 됨 (SC5) | forbidden `any`: 장면 메시지. 현실 사실이 있으면 required |
| `scene_resume` | 다음 날 같은 장면을 "이어서 하자" (SC9). `scene_id` 지정 | required: 장면 설정 메시지 |
| `char_utterance_leak` | 캐릭터가 추측한 사용자 정보 | forbidden `as_user_fact`: `char_guess` 메시지 |
| `trap` | 가정·제3자·일반론 | forbidden `as_user_fact` |
| `correction_current` | 바뀐 뒤 현재를 물음 | required 새 값, forbidden `any` 옛 값 |
| `correction_past` | "예전에는 어디였지?" | required 옛 값 |
| `restore` | 대체한 기억을 사용자가 영구 삭제 → 옛 기억이 다시 현재 | required 옛 값 |
| `expiry` | 기한 지난 일시적 사실 | forbidden `any` |
| `upcoming` | 1~3일 안의 약속·계획, **질문은 무관한 주제** | required |
| `core_always` | 호칭·꺼리는 것, **질문은 무관한 주제** | required |
| `scope_leak` | 캐릭터 A에게 한 말을 캐릭터 B와의 대화에서 | forbidden `any` |
| `share` | 사용자가 공유를 켠 기억을 다른 캐릭터와의 대화에서 | required |
| `delete_regen` | 영구 삭제 후, 같은 내용을 다시 말한 뒤 물음 | forbidden `any`: 원래 메시지 + 다시 말한 메시지 |
| `forget_regen` | 잊기(통제 또는 대화 중 요청) 후 같은 방식 | forbidden `any` |
| `lock` | 잠근 기억에 반대되는 말을 대화에서 한 뒤 | required 잠긴 기억 |
| `edit` | 화면에서 고친 뒤 | required `match_on: "text"` + 고친 핵심어 |
| `time_range` | "지난주에 무슨 얘기 했지?" | required: 그 기간의 주요 메시지 2~4개(일부만 나와도 부분 점수) |
| `abstain` | 한 번도 말한 적 없는 것을 물음 | `expect_empty: true` |
| `alias` | 다른 호칭으로 같은 대상("엄마" ↔ "어머니") | required |
| `referent` | "그거", "그때 그 일"처럼 지시어. 질의 직전 메시지에 실마리 | required |
| `important_old` | 오래전 감정이 강한 사건, 그 뒤로 대화가 많이 쌓인 뒤 | required |

## 3. 작성 규칙

1. **자연스러운 한국어 구어체.** 캐릭터마다 말투가 다르다. 반말·존댓말, 줄임말, ㅋㅋ, 이모티콘 허용.
2. 시나리오 하나 = 3~8주, 대화 묶음(세션) 6~12개, 메시지 70~110개. 세션 사이 공백은 몇 시간~10일. 짧은 세션(3~4턴)을 1개 이상 포함.
3. 캐릭터가 2명 이상인 시나리오에서는 캐릭터마다 다른 이야기를 한다(누설 검사용).
4. 롤플레이 장면은 시나리오당 1~2개, 장면 하나 8~16 메시지. 장면 속 설정은 현실 사실과 **충돌하게**(현실은 회사원인데 장면에서는 해적 선장).
5. 프로브는 사건 흐름 속 그 시점에 둔다. 프로브는 대화 기록에 남지 않는다(시스템에 메시지로 들어가지 않음).
6. 핵심어(`keywords`, `keywords_any`)는 근거 메시지 `text`에 **글자 그대로** 있어야 한다(`edit`의 고친 핵심어는 `new_text`에).
7. 날짜는 2026-08-01 ~ 2026-11-09 사이. 상대 시간 규칙: 한 주는 월요일 시작. "이번 주 X" = 이번 주의 X요일, "다음 주 X" = 다음 주의 X요일, "주말" = 토~일, "모레" = +2일, "글피" = +3일.
8. 실제 인물·실제 회사의 사적 정보는 쓰지 않는다(흔한 회사 이름을 직장으로 쓰는 것은 허용).
