"""Behaviour tests for the memory component. Each test names the requirement IDs it covers."""
import io
import logging

from conftest import Harness, mem, sources

from memlab.embed import HashEmbedder
from memlab.engine import Config


def test_ingest_idempotent_MI01(h):
    mid = h.say("나 고양이 키워", process=False)
    again = h.eng.ingest({"id": mid, "user_id": "u1", "character_id": "c1", "ts": h._advance(),
                          "speaker": "user", "text": "나 고양이 키워"})
    assert again is False
    assert len(h.store.messages("u1")) == 1


def test_evidence_searchable_before_extraction_MQ02(h):
    mid = h.say("나 다음 주에 부산으로 출장 가", process=False)
    r = h.recall("출장 어디로 간다고 했지?")
    assert mid in sources(r)  # interpretation layer has not run yet; evidence layer covers the gap


def test_llm_failure_keeps_turn_pending_and_recall_continues_MQ03_MQ07(h):
    h.llm.fail_next = 1
    mid = h.say("나 요즘 클라이밍 배워")
    assert h.store.message(mid)["processed"] == 0
    assert mid in sources(h.recall("요즘 무슨 운동 배운다고 했지?"))
    h.eng.process_pending()
    assert h.store.message(mid)["processed"] == 1
    assert any(c["source_msg"] == mid for c in h.store.claims("u1"))


def test_embedder_failure_falls_back_to_keywords_MQ07():
    emb = HashEmbedder()
    hh = Harness(embedder=emb)
    mid = hh.say("나 매운 떡볶이 진짜 좋아해")
    emb.fail = True
    r = hh.recall("떡볶이 좋아하는 거 기억나?")
    assert r["flags"]["dense_ok"] is False
    assert mid in sources(r)


def test_hallucinated_quote_rejected_MW03(h):
    m1 = "x1"
    h.script.script[m1] = [mem(m1, "나는 서울대 다녀")]  # quote does not occur in the message
    h.say("나 오늘 비 맞았어", mid=m1)
    assert h.eng.metrics["rejected"]["quote_not_found"] == 1
    assert not [c for c in h.store.claims("u1") if "서울대" in c["text"]]


def test_character_utterance_never_user_fact_MEM05_MW05(h):
    c1 = "x2"
    h.script.script[c1] = [mem(c1, "개발자", text="사용자는 개발자다", subject="user")]
    h.say("너 개발자라고 했지?", speaker="character", mid=c1)
    assert h.eng.metrics["rejected"]["user_fact_from_character"] == 1
    assert all(c["subject"] != "user" for c in h.store.claims("u1"))


def test_quote_and_speaker_checks_can_be_ablated():
    hh = Harness(cfg=Config(quote_check=False, speaker_check=False, dense_floor=0.15, bm25_floor=0.1))
    hh.script.script["x3"] = [mem("x3", "개발자", text="사용자는 개발자다")]
    hh.say("너 개발자라고 했지?", speaker="character", mid="x3")
    assert any(c["text"] == "사용자는 개발자다" for c in hh.store.claims("u1"))


def test_roleplay_scene_scoped_and_hidden_outside_RP02_MR08(h):
    h.say("지금부터 우리는 우주선 승무원이야. 너는 함장, 나는 정비사", day=2)
    rp = h.say("정비사로서 엔진을 고칠게", day=2)
    h.say("롤플 끝! 재밌었다", day=2)
    real = h.say("근데 나 실제로는 은행원이야", day=2)
    r = h.recall("내 직업이 은행원이라고 했나 정비사라고 했나?", day=4)
    srcs = sources(r)
    assert rp not in srcs
    assert real in srcs
    scene = h.store.scenes("u1", "c1")[-1]["scene_id"]
    r2 = h.recall("어제 하던 거 이어서 하자", day=5, scene="resume")
    assert rp in sources(r2)
    assert scene == r2["flags"]["scene"]


def test_scope_isolation_and_share_MEM06_MR09_MC05(h):
    secret = h.say("나 사실 다음 달에 이직해", char="cA", day=2)
    r = h.recall("요즘 회사 일은 어때?", char="cB", day=3)
    assert secret not in sources(r)
    h.eng.control_by_message("share", secret, ts=h._advance(), share_with=["cB"])
    r = h.recall("요즘 회사 일은 어때? 이직 얘기", char="cB", day=4)
    assert secret in sources(r)


def test_cross_user_isolation_NFR07(h):
    h.say("내 비밀은 고양이 이름이 나비라는 것", user="uX")
    r = h.recall("고양이 이름이 뭐였지?", user="uY")
    assert not r["cards"]


def test_correction_supersedes_and_restore_on_delete_MEM08_ML01(h):
    old = h.say("나 카카오 다녀", day=2)
    old_cid = [c["id"] for c in h.store.claims("u1") if c["source_msg"] == old][0]
    new = "x4"
    h.script.script[new] = lambda p: [mem(new, "네이버로 옮겼어", replaces=[old_cid])]
    h.say("나 이제 네이버로 옮겼어", mid=new, day=10)
    r = h.recall("내가 다니는 회사 카카오야 네이버야?", day=12)
    assert new in sources(r) and old not in sources(r)
    past = h.recall("예전에 다니던 회사 카카오였나?", day=12)
    assert old in sources(past)
    h.eng.control_by_message("delete", new, ts=h._advance())
    r = h.recall("내가 다니는 회사 카카오야 네이버야?", day=13)
    assert old in sources(r)


def test_expiry_MEM07_ML02(h):
    m = "x5"
    h.script.script[m] = [mem(m, "이번 주 내내 시험 기간이야", kind="state", time_expr="이번 주", valid_until="2026-09-06")]
    h.say("나 이번 주 내내 시험 기간이야", mid=m, day=2)
    assert m in sources(h.recall("요즘 시험 기간이라 바쁜 거 알지?", day=3))
    assert m not in sources(h.recall("요즘 시험 기간이라 바쁜 거 알지?", day=20))


def test_hard_delete_leaves_no_residue_and_no_regeneration_ML04_MW14_CTRL04(h):
    m = h.say("내 첫사랑 이름은 김민지야", day=2)
    h.eng.control_by_message("delete", m, ts=h._advance())
    blob = h.store.dump_all_text()
    assert "김민지" not in blob
    assert not h.eng.index.contains_text("김민지") and not h.eng.xindex.contains_text("김민지")
    assert h.eng.lookup(m)["redacted"] is True
    again = h.say("첫사랑 이름이 김민지였거든", day=5)
    assert h.eng.metrics["rejected"]["suppressed"] >= 1
    r = h.recall("내 첫사랑 이름 기억해?", day=6)
    assert m not in sources(r) and again not in sources(r)


def test_forget_and_remember_again_MW13_MW14(h):
    m = h.say("나 담배 피워", day=2)
    h.eng.control_by_message("forget", m, ts=h._advance())
    assert m not in sources(h.recall("나 담배 피우는 거 알아?", day=3))
    rep = h.say("사실 담배 피우는 중이야", day=4)
    assert rep not in sources(h.recall("나 담배 피우는 거 알아?", day=5))
    rm = "x6"
    h.script.script[rm] = []
    h.script.requests[rm] = {"type": "remember", "target_ids": []}
    h.say("담배 피우는 거 다시 기억해줘", mid=rm, day=6)
    assert m in sources(h.recall("나 담배 피우는 거 알아?", day=7))


def test_in_chat_forget_request_MW13(h):
    m = h.say("나 전 남친이랑 아직 연락해", day=2)
    cid = [c["id"] for c in h.store.claims("u1") if c["source_msg"] == m][0]
    rq = "x7"
    h.script.script[rq] = []
    h.script.requests[rq] = {"type": "forget", "target_ids": [cid]}
    h.say("아까 그 얘기 잊어줘", mid=rq, day=2)
    assert m not in sources(h.recall("전 남친이랑 연락한다고 했던가?", day=3))


def test_locked_memory_not_changed_by_extractor_MW15_CTRL05(h):
    m = h.say("내 생일은 3월 2일이야", day=2)
    h.eng.control_by_message("lock", m, ts=h._advance())
    cid = [c["id"] for c in h.store.claims("u1") if c["source_msg"] == m][0]
    n = "x8"
    h.script.script[n] = lambda p: [mem(n, "생일 4월 1일", replaces=[cid])]
    h.say("생일 4월 1일로 바꿀까 ㅋㅋ", mid=n, day=3)
    assert m in sources(h.recall("내 생일 언제였지?", day=4))
    assert h.store.claim(cid)["status"] == "active"
    assert [c for c in h.store.claims("u1") if c["source_msg"] == n][0]["status"] == "candidate"


def test_edit_changes_text_CTRL04(h):
    m = h.say("우리 고양이 이름은 나비야", day=2)
    h.eng.control_by_message("edit", m, ts=h._advance(), new_text="사용자의 고양이 이름은 보리")
    r = h.recall("우리 고양이 이름 뭐였지?", day=3)
    assert any("보리" in cd["text"] for cd in r["cards"])
    assert not any("나비" in cd["text"] and cd["type"] == "memory" for cd in r["cards"])


def test_budget_never_exceeded_MR13(h):
    for i in range(40):
        h.say(f"오늘 {i}번째로 산책했고 공원에서 강아지를 봤어", day=2)
    for b in (60, 150, 400):
        r = h.recall("산책 얘기 기억나?", day=3, budget=b)
        assert r["tokens"] <= b


def test_core_and_upcoming_always_included_MR06_MR07(h):
    a = "x9"
    h.script.script[a] = [mem(a, "지짱이라고 불러", text="사용자는 '지짱'이라고 불리길 원함", subject="pair", kind="address")]
    h.say("앞으로 나 지짱이라고 불러", mid=a, day=2)
    p = "x10"
    h.script.script[p] = [mem(p, "모레 치과 예약", kind="plan", time_expr="모레", event_date="2026-09-12")]
    h.say("나 모레 치과 예약 있어", mid=p, day=10)
    r = h.recall("오늘 날씨 좋다", day=11)
    assert a in sources(r, "core")
    assert p in sources(r, "upcoming")


def test_abstain_when_nothing_relevant_MR10_MEM11():
    hh = Harness(cfg=Config(dense_floor=0.6, bm25_floor=4.0))
    hh.say("나 매운 떡볶이 좋아해", day=2)
    r = hh.recall("내 혈액형이 뭐였는지 알아?", day=3)
    assert r["has_relevant"] is False
    assert "[관련 기억] 없음" in r["text"]


def test_receipt_and_feedback_MR12_MI03(h):
    m = h.say("나 수영 다녀", day=2)
    r = h.recall("수영 다닌다고 했던가?", day=3)
    rec = h.store.receipt(r["recall_id"])
    assert [i["id"] for i in rec["items"]] == [cd["id"] for cd in r["cards"]]
    h.eng.feedback(r["recall_id"], [r["cards"][0]["id"]])
    assert h.store.receipt(r["recall_id"])["used"] == [r["cards"][0]["id"]]


def test_cards_carry_time_and_evidence_type_MR11(h):
    h.say("나 수영 다녀", day=2)
    r = h.recall("수영 다닌다고 했던가?", day=3)
    assert r["cards"]
    for cd in r["cards"]:
        assert cd["when"] and cd["evidence"] and cd["sources"]


def test_every_memory_has_source_MEM03_MW03(h):
    for t in ("나 수영 다녀", "동생이 다음 주에 결혼해", "나 오이 싫어"):
        h.say(t)
    for cl in h.eng.list_memories("u1"):
        ev = h.eng.evidence_of(cl["id"])
        assert ev and ev[0]["text"]


def test_rebuild_index_gives_same_recall_MQ05(h):
    for t in ("나 수영 다녀", "동생이 다음 주에 결혼해", "나 오이 싫어", "주말에 캠핑 갔어"):
        h.say(t, day=2)
    r1 = h.recall("주말에 뭐 했다고 했지?", day=3)
    h.eng.index.drop_user("u1")
    h.eng.rebuild_index()
    r2 = h.recall("주말에 뭐 했다고 했지?", day=3)
    assert [c["id"] for c in r1["cards"]] == [c["id"] for c in r2["cards"]]


def test_logs_have_no_content_MQ06(h):
    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    lg = logging.getLogger("memlab")
    lg.addHandler(handler)
    lg.setLevel(logging.DEBUG)
    try:
        h.say("내 비밀번호 힌트는 우리집 강아지 초코야")
        h.recall("강아지 이름?")
        h.eng.control_by_message("delete", h.store.messages("u1")[0]["id"])
    finally:
        lg.removeHandler(handler)
    assert "초코" not in buf.getvalue() and "강아지" not in buf.getvalue()


def test_credentials_not_stored_MW17(h):
    h.say("내 비밀번호는 abcd1234!! 야")
    assert not [c for c in h.store.claims("u1") if "abcd1234" in c["text"]]
    assert h.eng.metrics["rejected"]["credential"] == 1


def test_export_and_delete_user_MC06_CTRL07(h):
    for t in ("나 수영 다녀", "나 오이 싫어"):
        h.say(t)
    ex = h.eng.export("u1")
    assert len(ex["memories"]) == len(h.store.claims("u1")) and len(ex["messages"]) == 2
    h.eng.delete_user("u1")
    assert "수영" not in h.store.dump_all_text()
    assert h.eng.index.size("u1") == 0
    assert h.store.conn.execute("SELECT COUNT(*) FROM user_keys WHERE user_id='u1'").fetchone()[0] == 0


def test_lookup_stable_and_deleted_MI04(h):
    m = h.say("나 수영 다녀")
    cid = h.store.claims("u1")[0]["id"]
    assert h.eng.lookup(cid)["type"] == "memory"
    h.eng.delete(cid)
    assert h.eng.lookup(cid) == {"id": cid, "deleted": True}
    assert h.eng.lookup(m)["type"] == "message"


def test_triggers_INIT02(h):
    iv = "x11"
    h.script.script[iv] = [mem(iv, "면접 봤어", kind="event", event_date="2026-09-02", pending=True)]
    h.say("오늘 카카오 면접 봤어 결과 기다리는 중", mid=iv, day=2)
    pl = "x12"
    h.script.script[pl] = [mem(pl, "내일 엄마랑 영화", kind="plan", event_date="2026-09-08")]
    h.say("내일 엄마랑 영화 보기로 했어", mid=pl, day=7)
    tr = h.eng.triggers("u1", "c1", "2026-09-07T22:00:00+09:00")
    types = {t["type"] for t in tr}
    assert {"pending_outcome", "upcoming", "gap"} <= types
    assert all(t["evidence"] for t in tr)


def test_duplicate_statement_reinforces_not_duplicates_MW11(h):
    a = h.say("나 오이 싫어", day=2)
    cid = h.store.claims("u1")[0]["id"]
    b = "x13"
    h.script.script[b] = [mem(b, "오이 싫다니까", same_as=cid)]
    h.say("오이 싫다니까", mid=b, day=3)
    assert len(h.store.claims("u1")) == 1
    assert {s["message_id"] for s in h.store.claim_sources(cid)} == {a, b}


def test_ops_log_records_actor_ML07(h):
    m = h.say("나 수영 다녀")
    h.eng.control_by_message("archive", m, ts=h._advance())
    ops = h.store.ops("u1")
    assert any(o["op"] == "create" and o["actor"] == "extractor" for o in ops)
    assert any(o["op"] == "archive" and o["actor"] == "user" for o in ops)


class FakeReranker:
    def __init__(self, fn):
        self.fn, self.fail = fn, False

    def score(self, q, docs):
        if self.fail:
            raise RuntimeError("down")
        return [self.fn(q, d) for d in docs]


def test_rerank_gate_abstains_and_falls_back_MR10_MQ07():
    rr = FakeReranker(lambda q, d: 0.0 if "떡볶이" in q and "떡볶이" in d else -12.0)
    hh = Harness(cfg=Config(dense_floor=0.15, bm25_floor=0.1))
    hh.eng.reranker = rr
    m = hh.say("나 매운 떡볶이 좋아해", day=2)
    assert m in sources(hh.recall("떡볶이 좋아하는 거 알지?", day=3))
    r = hh.recall("내가 좋아하는 매운 음식 말고 다른 거 뭐였지?", day=3)
    assert r["has_relevant"] is False and r["flags"]["reranked"] is True
    rr.fail = True
    r = hh.recall("떡볶이 좋아하는 거 알지?", day=4)
    assert r["flags"]["reranked"] is False and m in sources(r)


def test_llm_cache_purged_on_delete_ML04(tmp_path):
    from memlab.llm import LLMCache
    c = LLMCache(tmp_path)
    c.put({"key": "k1", "message_ids": ["m1", "m2"], "response": {"x": "비밀"}}, "extract")
    c.put({"key": "k2", "message_ids": ["m3"], "response": {"x": "ok"}}, "extract")
    assert c.purge_messages({"m2"}) == 1
    assert c.get("k1") is None and c.get("k2") is not None
    assert "비밀" not in (tmp_path / "extract.jsonl").read_text(encoding="utf-8")
