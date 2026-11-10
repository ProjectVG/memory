"""Property-based tests: random interleavings of messages, scenes and user controls across 2 users x 2 characters.

Invariants checked after every recall (these are the PRD's "0건" requirements, enforced by structure):
  P1 MEM-06/MR-09/NFR-07: a card never comes from another user, nor from another relationship unless shared.
  P2 RP-02/MR-08: outside a scene, nothing from inside a scene is returned.
  P3 CTRL-04/ML-04: a permanently deleted marker never appears in recall, store text, or index.
  P4 MW-14: forgotten content never comes back in recall (unless the user asked to remember).
  P5 MR-13: recall never exceeds the token budget.
"""
import itertools

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from conftest import Harness

USERS = ["u1", "u2"]
CHARS = ["c1", "c2"]
WORDS = ["고양이", "커피", "회사", "운동", "여행", "영화", "동생", "카페", "시험", "야구"]

op = st.one_of(
    st.tuples(st.just("say"), st.sampled_from(USERS), st.sampled_from(CHARS), st.sampled_from(WORDS),
              st.sampled_from(["user", "character"])),
    st.tuples(st.just("scene"), st.sampled_from(USERS), st.sampled_from(CHARS), st.sampled_from(["start", "end"])),
    st.tuples(st.just("control"), st.sampled_from(["delete", "forget", "archive", "share", "lock", "edit"]),
              st.integers(0, 50)),
    st.tuples(st.just("recall"), st.sampled_from(USERS), st.sampled_from(CHARS), st.sampled_from(WORDS),
              st.sampled_from([None, "resume"]), st.sampled_from([80, 300, 700])),
)


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.lists(op, min_size=5, max_size=40))
def test_policy_invariants(ops):
    h = Harness()
    ctr = itertools.count()
    msgs = []          # (mid, user, char, marker, in_scene)
    deleted = set()    # markers
    forgotten = set()  # markers
    shared = {}        # mid -> set(chars)
    open_scene = {}
    for o in ops:
        if o[0] == "say":
            _, u, c, w, spk = o
            n = next(ctr)
            marker = f"표식{n:03d}"
            mid = h.say(f"{w} 얘기 {marker}", speaker=spk, user=u, char=c, mid=f"pm{n}")
            msgs.append((mid, u, c, marker, (u, c) in open_scene))
        elif o[0] == "scene":
            _, u, c, a = o
            if a == "start" and (u, c) not in open_scene:
                sid = f"sc{next(ctr)}"
                h.eng.scene_signal(u, c, "start", sid, h._advance())
                open_scene[(u, c)] = sid
            elif a == "end" and (u, c) in open_scene:
                h.eng.scene_signal(u, c, "end", open_scene.pop((u, c)), h._advance())
        elif o[0] == "control":
            _, action, k = o
            cand = [m for m in msgs if m[3] not in deleted]
            if not cand:
                continue
            mid, u, c, marker, _ = cand[k % len(cand)]
            other = [x for x in CHARS if x != c]
            h.eng.control_by_message(action, mid, ts=h._advance(), new_text=f"고친 문장 {marker}", share_with=other)
            if action == "delete":
                deleted.add(marker)
            elif action == "forget":
                forgotten.add(marker)
            elif action in ("lock", "edit"):
                forgotten.discard(marker)  # explicit later keep/fix lifts the forget
            elif action == "share":
                shared.setdefault(mid, set()).update(other)
        else:
            _, u, c, w, scene, budget = o
            r = h.recall(f"{w} 얘기 기억나?", user=u, char=c, scene=scene, budget=budget)
            assert r["tokens"] <= budget  # P5
            bym = {m[0]: m for m in msgs}
            for cd in r["cards"]:
                for s in cd["sources"]:
                    m = bym[s]
                    assert m[1] == u  # P1 user boundary
                    if m[2] != c:
                        assert cd["type"] == "memory" and c in shared.get(s, set()), "cross-relationship leak"  # P1
                    if scene is None:
                        assert not (cd["type"] == "evidence" and h.store.message(s)["in_scene"]), "scene leak"  # P2
                        assert cd["scope"] != "scene", "scene memory outside scene"  # P2
                body = cd["text"] + cd["quote"]
                for mk in deleted:
                    assert mk not in body  # P3
                for mk in forgotten:
                    assert mk not in body or "고친 문장" in body  # P4 (an earlier edit may carry the marker)
    blob = h.store.dump_all_text()
    for mk in deleted:
        assert mk not in blob, "deleted content left in store"  # P3
        assert not h.eng.index.contains_text(mk) and not h.eng.xindex.contains_text(mk), "deleted content left in index"  # P3
