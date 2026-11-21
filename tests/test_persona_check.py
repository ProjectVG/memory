"""MW-19: character self-memories that contradict the character's setting are not created; CHAR-04 re-check."""
from conftest import Harness, mem

from memlab.llm import LLMUnavailable

PERSONA = {"name": "서하", "facts": ["고양이 먼지는 두 살쯤이다.", "단 음식은 별로다."]}


def _harness(verdicts, fail=False):
    """verdicts: function(claim_text) -> verdict. Wraps the scripted extractor with a persona checker."""
    h = Harness()
    calls = []
    extract = h.script

    def handler(purpose, payload):
        if purpose == "persona_check":
            calls.append(payload)
            if fail:
                raise LLMUnavailable("down")
            return {"results": [{"i": c["i"], "verdict": verdicts(c["text"]), "conflict": ""}
                                for c in payload["claims"]]}
        return extract(purpose, payload)

    h.llm.handler = handler
    return h, calls


def _char_texts(h):
    return sorted(cl["text"] for cl in h.eng.list_memories("u1", "c1", include_archived=False)
                  if cl["subject"] == "character")


def _say_char(h, mid, text, claim):
    h.script.script[mid] = [mem(mid, text, text=claim, subject="character", evidence="char_self")]
    h.say(text, speaker="character", mid=mid)


def test_contradicting_self_memory_is_dropped_new_one_kept():
    h, calls = _harness(lambda t: "contradicts" if "다섯" in t else "new")
    h.eng.set_persona("c1", PERSONA)
    _say_char(h, "a1", "먼지 다섯 살이야", "캐릭터(서하)의 고양이 먼지는 다섯 살이다.")
    _say_char(h, "a2", "오늘 점심은 김밥 먹었어", "캐릭터(서하)는 오늘 점심에 김밥을 먹었다.")
    assert _char_texts(h) == ["캐릭터(서하)는 오늘 점심에 김밥을 먹었다."]
    assert h.eng.metrics["rejected"]["contradicts_persona"] == 1
    assert calls[0]["character"]["facts"] == PERSONA["facts"]


def test_no_persona_registered_means_no_check_and_no_extra_call():
    h, calls = _harness(lambda t: "contradicts")
    _say_char(h, "b1", "먼지 다섯 살이야", "캐릭터(서하)의 고양이 먼지는 다섯 살이다.")
    assert len(_char_texts(h)) == 1 and calls == []


def test_user_memories_are_never_sent_to_the_check():
    h, calls = _harness(lambda t: "contradicts")
    h.eng.set_persona("c1", PERSONA)
    h.say("나 단 거 좋아해")
    assert calls == [] and h.eng.list_memories("u1", "c1")


def test_checker_down_drops_only_character_memories():
    h, _ = _harness(lambda t: "new", fail=True)
    h.eng.set_persona("c1", PERSONA)
    _say_char(h, "c1m", "먼지 두 살이야", "캐릭터(서하)의 고양이 먼지는 두 살이다.")
    h.say("나 오늘 야근했어")
    assert _char_texts(h) == []
    assert h.eng.metrics["rejected"]["persona_check_unavailable"] == 1
    assert any(cl["subject"] == "user" for cl in h.eng.list_memories("u1", "c1"))


def test_recheck_archives_old_contradictions_after_setting_change():
    h, _ = _harness(lambda t: "contradicts" if "다섯" in t else "consistent")
    _say_char(h, "d1", "먼지 다섯 살이야", "캐릭터(서하)의 고양이 먼지는 다섯 살이다.")   # made before the setting existed
    _say_char(h, "d2", "나 단 건 별로야", "캐릭터(서하)는 단 음식을 별로 안 좋아한다.")
    h.eng.set_persona("c1", PERSONA)
    dry = h.eng.recheck_persona("u1", "c1", dry_run=True)
    assert [x["text"] for x in dry] == ["캐릭터(서하)의 고양이 먼지는 다섯 살이다."] and len(_char_texts(h)) == 2
    hits = h.eng.recheck_persona("u1", "c1")
    assert len(hits) == 1 and _char_texts(h) == ["캐릭터(서하)는 단 음식을 별로 안 좋아한다."]
    arch = [cl for cl in h.eng.list_memories("u1", "c1") if cl["status"] == "archived"]
    assert arch[0]["archived_reason"] == "contradicts_persona"   # archived, restorable, not deleted
    h.eng.restore(arch[0]["id"])
    assert len(_char_texts(h)) == 2
