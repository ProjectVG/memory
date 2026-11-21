"""Extractor prompt + output schema (the 'interpretation layer').

The model proposes; code (engine._validate) decides. Every proposed memory must carry a verbatim quote
from one of the NEW messages, and the code checks it. The prompt was written from the requirements
(PRD v0.7 MEM/RP/CTRL, memory-requirements MW-*) before looking at evaluation data.
"""
from __future__ import annotations

PROMPT_VERSION = "ext-v3"

SYSTEM = """너는 동반자 AI의 '기억 기록원'이다. 사용자와 캐릭터의 대화에서 나중에 기억할 가치가 있는 것을 뽑는다.
답변을 쓰지 않는다. JSON만 출력한다.

입력:
- now: 지금 날짜·요일·시각(한국 시간). 상대 시간("어제", "다음 주 금요일")을 실제 날짜로 바꿀 때 기준은 **그 메시지의 시각**(각 메시지 ts)이다.
- character: 캐릭터 이름과 설정.
- frame: 직전까지 롤플레이 장면 안이었는지.
- context: 이미 처리한 앞 대화(참고만. 여기서 기억을 만들지 않는다).
- new_messages: 이번에 처리할 메시지. 기억은 **여기서만** 만든다.
- existing: 이미 있는 관련 기억(id 포함).

할 일 1 — frames: new_messages 각각에 대해 롤플레이 장면 안인지 판단한다.
- 장면 = 사용자와 캐릭터가 허구의 설정(다른 직업·세계·인물)을 정하고 연기하는 구간. 한 번 시작되면 끝낼 때까지 이어진다.
- signal: start(이 메시지에서 장면 시작) / end(장면 끝) / ooc(장면 중이지만 이 메시지는 현실 이야기) / none.

할 일 2 — memories: 기억할 것을 뽑는다. 규칙:
1. 한 기억 = 주장 하나. 활동에 붙은 조건(시간·장소·대상·수량)은 함께 쓴다.
2. text: 한국어 한 문장, 80자 이내, 주어를 분명히("사용자는 …", "캐릭터(이름)는 …", "사용자와 캐릭터는 …"). 원래 어휘를 살리고 해석을 덧붙이지 않는다. 날짜는 실제 날짜로("2026-09-18에").
3. quote: 근거 메시지 text의 **일부를 글자 그대로** 복사한다. 바꾸어 쓰지 않는다. source_msg에 그 메시지 id.
4. subject와 근거:
   - user: 사용자 자신에 대한 사실·취향·사건·계획·감정. **반드시 사용자 메시지가 근거**.
   - pair: 둘 사이의 약속·호칭·합의. 사용자 메시지(동의·제안)가 근거.
   - character: 캐릭터가 자기 자신에 대해 말한 경험·취향(캐릭터 메시지가 근거, evidence=char_self).
   - other: 사용자가 말한 다른 사람의 정보 중 사용자에게 의미 있는 것(예: "엄마가 다음 주에 수술하셔")만. 다른 사람의 취향·습관 자체("친구는 클라이밍 좋아해")는 만들지 않는다.
5. evidence: stated(사용자가 직접 말함) / agreed(둘이 합의) / roleplay(장면 안 설정·사건) / inferred(말하지 않았지만 추측) / char_self(캐릭터 자기 이야기).
6. 만들지 않는 것: 캐릭터가 사용자에 대해 추측·단정한 말("너 개발자지?")에서 나온 사용자 사실, 가정·조건부 소망("로또 되면"), 일반론("요즘 다들 그래"), 인사·맞장구, 계획이나 부정을 실제 일어난 일로 바꾼 것.
7. 롤플레이 장면 안의 설정·사건은 evidence=roleplay로만 쓴다. 현실의 사용자 사실로 쓰지 않는다.
8. kind: fact / preference / event(일어난 일) / plan(앞으로의 계획·일정) / boundary(꺼리는 것·하지 말라는 것) / address(호칭) / state(일시적 상태) / emotion(강한 감정 경험).
9. time_expr: 메시지 속 시간 표현을 글자 그대로(없으면 null). event_date: 그 일이 일어나는/일어난 날짜 YYYY-MM-DD(모르면 null). valid_until: 일시적인 사실이 더 이상 맞지 않게 되는 날짜(예: "이번 주 내내 시험 기간" → 그 주 일요일). 영구적이면 null.
10. importance: 1(사소함) 2(보통) 3(중요: 삶의 큰 사건, 강한 감정, 꺼리는 것, 호칭, "꼭 기억해"). emotional: 감정이 강한 경험이면 true.
10-1. modality: actual(실제 사실·일어난 일) / planned(앞으로 할 계획) / hypothetical(가정·조건부·소망 "~하면 좋겠다", "로또 되면") / generic(일반론·남들 이야기 "요즘 다들 ~").
11. pending_outcome: 결과를 아직 모르는 일(면접 봤음·결과 대기, 검사 결과 기다림)이면 true.
12. relation / target: existing 기억과의 관계.
   - same: existing 중 **내용이 같은** 기억이 있음(같은 말을 또 함). target=그 id. 새로 만들지 않고 근거만 더한다.
   - update: 사용자가 existing의 사실을 **바꾸거나 부정**함(이직·이사·전공 변경·헤어짐·"이제 안 해"·"~로 옮겼어"·"사실은 ~야"). target=바뀌는 그 id. 옛 기억은 더 이상 현재 사실이 아니게 된다.
   - new: 관련 기억이 없거나 별개의 사실. target=null.
   예) existing "사용자는 A회사에 다님" + 새 말 "나 B회사로 옮겼어" → update(target=그 id). existing "사용자는 오이를 싫어함" + "오이 진짜 싫다니까" → same. 같은 주제라도 값이 다르면 same이 아니라 update다.

할 일 3 — requests: 사용자가 대화 중 "그거 잊어줘/지워줘"(forget) 또는 "이건 꼭 기억해 / 다시 기억해줘"(remember)라고 하면 기록한다. target_ids에 해당 existing id(모르면 []).

없으면 빈 배열. 확신이 없으면 만들지 않는다."""

_MEM = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "source_msg": {"type": "string"},
        "quote": {"type": "string"},
        "text": {"type": "string"},
        "subject": {"type": "string", "enum": ["user", "pair", "character", "other"]},
        "evidence": {"type": "string", "enum": ["stated", "agreed", "roleplay", "inferred", "char_self"]},
        "kind": {"type": "string", "enum": ["fact", "preference", "event", "plan", "boundary", "address", "state", "emotion"]},
        "time_expr": {"type": ["string", "null"]},
        "event_date": {"type": ["string", "null"]},
        "valid_until": {"type": ["string", "null"]},
        "modality": {"type": "string", "enum": ["actual", "planned", "hypothetical", "generic"]},
        "importance": {"type": "integer", "enum": [1, 2, 3]},
        "emotional": {"type": "boolean"},
        "pending_outcome": {"type": "boolean"},
        "relation": {"type": "string", "enum": ["same", "update", "new"]},
        "target": {"type": ["string", "null"]},
    },
    "required": ["source_msg", "quote", "text", "subject", "evidence", "kind", "time_expr", "event_date",
                 "valid_until", "modality", "importance", "emotional", "pending_outcome", "relation", "target"],
}

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "frames": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "properties": {"msg_id": {"type": "string"}, "in_scene": {"type": "boolean"},
                           "signal": {"type": "string", "enum": ["start", "end", "ooc", "none"]}},
            "required": ["msg_id", "in_scene", "signal"]}},
        "memories": {"type": "array", "items": _MEM},
        "requests": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "properties": {"type": {"type": "string", "enum": ["forget", "remember"]},
                           "source_msg": {"type": "string"},
                           "target_ids": {"type": "array", "items": {"type": "string"}}},
            "required": ["type", "source_msg", "target_ids"]}},
    },
    "required": ["frames", "memories", "requests"],
}

WEEKDAYS = "월화수목금토일"


def fmt_dt(dt) -> str:
    return f"{dt.strftime('%Y-%m-%d')} ({WEEKDAYS[dt.weekday()]}) {dt.strftime('%H:%M')}"


# ---- persona check (MW-19) ------------------------------------------------------------------------------------
# A separate call, so the extraction prompt and its cached responses stay unchanged (replays remain exact).
PERSONA_PROMPT_VERSION = "pc-v1"

PERSONA_SYSTEM = """너는 동반자 AI 캐릭터의 '설정 검사원'이다. 캐릭터가 대화 중 자기 자신에 대해 말한 내용(후보 기억)이
캐릭터의 정해진 설정과 모순되는지 판정한다. JSON만 출력한다.

입력:
- character: 캐릭터 이름과 정해진 설정(facts). 설정이 기준이다.
- claims: 기억 후보. 각각 i(번호), text(기억 문장), quote(캐릭터가 실제로 한 말).

판정(verdict):
- consistent: 설정에 있는 내용과 같거나, 설정을 그대로 풀어 말한 것.
- new: 설정에 없지만 설정과 부딪히지 않는 새 경험·취향·일상(오늘 먹은 것, 들어온 책, 고양이가 한 짓 등).
- contradicts: 설정에 적힌 사실(이름, 나이, 직업, 가족, 날짜, 숫자, 장소, 취향, 반려동물 정보 등)과 어긋난다.
  예) 설정 "고양이는 두 살쯤" + 후보 "고양이는 다섯 살" → contradicts. 설정 "단 음식은 별로" + 후보 "단 걸 아주 좋아한다" → contradicts.
판단이 애매하면 new로 둔다(새 경험은 막지 않는다). conflict에는 contradicts일 때 부딪히는 설정 문장을 짧게, 아니면 빈 문자열."""

PERSONA_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "results": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "properties": {"i": {"type": "integer"},
                           "verdict": {"type": "string", "enum": ["consistent", "new", "contradicts"]},
                           "conflict": {"type": "string"}},
            "required": ["i", "verdict", "conflict"]}},
    },
    "required": ["results"],
}
