"""Systems under comparison, behind one adapter interface used by the eval runner.

Adapter interface:
  ingest(msg) ; scene(action, scene_id, ts) ; tick(until_ts) ; control(action, target_msg, ts, new_text, share_with)
  recall(user, char, text, now, scene, budget) -> {"cards": [{sources, text, quote, subject, section, type}], "has_relevant"}
  claims_view() -> list of claims (for extraction-level metrics) ; cost/latency stats

B0 RecentWindow : last messages of the relationship within the budget (M0's simplest baseline)
B1 RawSearch    : every message of the relationship searched (kiwi BM25 + dense, RRF); top results within budget
B2 NaiveExtract : LLM extracts user facts per turn, ADD/UPDATE/DELETE against similar memories, dense top-k
                  retrieval, memories keyed by user only (shared across characters), no quotes/scope/evidence types.
                  Our own prompt in the style of common memory layers (Mem0-like); no external code or prompt copied.
B3 ClaimsOnly   : the proposed engine with the evidence layer disabled (closest to the human design's read path)
P  Proposed     : MemoryEngine with defaults
"""
from __future__ import annotations

import threading
import time
import uuid
from datetime import datetime

from ..engine import Config, MemoryEngine, count_tokens
from ..index import SearchIndex
from ..llm import LLMUnavailable
from ..store import Store
from ..textnorm import norm

_EMB_LOCK = threading.Lock()


class LockedEmbedder:
    """Serialize access to a shared (GPU) embedder across threads."""

    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name

    @property
    def fail(self):
        return self.inner.fail

    @fail.setter
    def fail(self, v):
        self.inner.fail = v

    def encode(self, texts, role="passage"):
        with _EMB_LOCK:
            return self.inner.encode(texts, role)

    def forget_text(self, text):
        with _EMB_LOCK:
            self.inner.forget_text(text)


def _ts(s) -> float:
    return datetime.fromisoformat(s).timestamp()


class EngineSystem:
    def __init__(self, llm, embedder, cfg: Config, lag_s: float = 20.0, reranker=None):
        self.eng = MemoryEngine(Store(":memory:"), llm, embedder, cfg, reranker=reranker)
        self.lag = lag_s
        self.name = cfg.name

    def ingest(self, m):
        self.eng.ingest(m)

    def scene(self, user, char, action, scene_id, ts):
        self.eng.scene_signal(user, char, action, scene_id, ts)

    def tick(self, now_ts: float):
        self.eng.process_pending(until_ts=now_ts - self.lag)

    def flush(self):
        self.eng.process_pending()

    def control(self, action, target, ts, new_text=None, share_with=None):
        self.eng.control_by_message(action, target, ts=ts, new_text=new_text, share_with=share_with)

    def recall(self, user, char, text, now, scene, budget, debug=False):
        return self.eng.recall({"user_id": user, "character_id": char, "text": text, "now": now,
                                "scene": scene, "budget_tokens": budget, "debug": debug})

    def claims_view(self, user):
        sup = self.eng._superseded_set(user)
        out = []
        for c in self.eng.store.claims(user):
            d = dict(c)
            d["sources"] = [s["message_id"] for s in self.eng.store.claim_sources(c["id"])]
            d["current"] = c["status"] != "archived" and c["id"] not in sup
            out.append(d)
        return out


class _MsgStoreSystem:
    """Shared logic for B0/B1: raw messages per relationship; controls edit the raw text."""

    def __init__(self):
        self.msgs: dict[tuple, list[dict]] = {}
        self.by_id: dict[str, dict] = {}

    def ingest(self, m):
        if m["id"] in self.by_id:
            return
        rec = dict(m)
        rec["t"] = _ts(m["ts"])
        self.msgs.setdefault((m["user_id"], m["character_id"]), []).append(rec)
        self.by_id[m["id"]] = rec

    def scene(self, *a):
        pass

    def tick(self, now_ts):
        pass

    def flush(self):
        pass

    def control(self, action, target, ts, new_text=None, share_with=None):
        m = self.by_id.get(target)
        if not m:
            return
        if action in ("delete", "forget"):
            m["text"] = ""
        elif action == "edit":
            m["text"] = new_text or ""
        self._changed(m)

    def _changed(self, m):
        pass

    def claims_view(self, user):
        return []

    @staticmethod
    def _card(m, section="relevant"):
        return {"id": m["id"], "type": "evidence", "section": section, "text": m["text"], "quote": m["text"],
                "subject": None, "speaker": m["speaker"], "sources": [m["id"]], "scope": "relationship",
                "rendered": f"- {'사용자' if m['speaker'] == 'user' else '캐릭터'}: {m['text']}"}


class RecentWindow(_MsgStoreSystem):
    name = "B0-recent"

    def recall(self, user, char, text, now, scene, budget):
        t0 = time.perf_counter()
        nt = _ts(now)
        hist = [m for m in self.msgs.get((user, char), []) if m["t"] <= nt and m["text"]]
        cards, used = [], 0
        for m in reversed(hist):
            c = self._card(m)
            k = count_tokens(c["rendered"])
            if used + k > budget:
                break
            used += k
            cards.append(c)
        return {"cards": cards, "has_relevant": bool(cards), "tokens": used,
                "timings": {"total_ms": (time.perf_counter() - t0) * 1000}}


class RawSearch(_MsgStoreSystem):
    name = "B1-raw"

    def __init__(self, embedder, tokenizer="kiwi"):
        super().__init__()
        self.index = SearchIndex(embedder, tokenizer)

    def ingest(self, m):
        new = m["id"] not in self.by_id
        super().ingest(m)
        if new and m["text"]:
            self.index.upsert(m["user_id"], m["id"], m["text"])

    def _changed(self, m):
        if m["text"]:
            self.index.upsert(m["user_id"], m["id"], m["text"])
        else:
            self.index.remove(m["user_id"], m["id"])

    def recall(self, user, char, text, now, scene, budget, k=8):
        t0 = time.perf_counter()
        nt = _ts(now)
        allowed = {m["id"] for m in self.msgs.get((user, char), []) if m["t"] <= nt and m["text"]}
        ranked, _, _ = self.index.search(user, text, allowed)
        cards, used = [], 0
        for did, _ in ranked[:k]:
            c = self._card(self.by_id[did])
            n = count_tokens(c["rendered"])
            if used + n > budget:
                break
            used += n
            cards.append(c)
        return {"cards": cards, "has_relevant": bool(cards), "tokens": used,
                "timings": {"total_ms": (time.perf_counter() - t0) * 1000}}


NAIVE_VERSION = "naive-v1"
NAIVE_SYSTEM = """너는 대화에서 사용자에 대한 기억을 관리한다.
입력: now(날짜), conversation(이번 대화 메시지들, role은 user 또는 assistant), memories(이미 저장된 관련 기억과 id).
사용자에 대한 사실·취향·계획·사건을 짧은 한국어 문장으로 뽑고, 저장된 기억과 비교해 작업을 정한다:
- ADD: 새 사실 (id는 빈 문자열)
- UPDATE: 저장된 기억의 내용이 바뀌거나 더 자세해짐 (그 id와 새 text)
- DELETE: 저장된 기억이 이제 틀림 (그 id)
msg: 그 사실이 나온 conversation 메시지의 번호(0부터).
상대 시간은 날짜로 바꾼다. 기억할 것이 없으면 빈 배열."""
NAIVE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {"ops": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "properties": {"op": {"type": "string", "enum": ["ADD", "UPDATE", "DELETE"]},
                       "id": {"type": "string"}, "text": {"type": "string"},
                       "msg": {"type": "integer"}},
        "required": ["op", "id", "text", "msg"]}}},
    "required": ["ops"],
}


class NaiveExtract:
    name = "B2-naive"

    def __init__(self, llm, embedder, lag_s: float = 20.0):
        self.llm = llm
        self.lag = lag_s
        self.index = SearchIndex(embedder, "kiwi")
        self.mems: dict[str, dict] = {}       # id -> {user, text, sources, t}
        self.pending: list[dict] = []
        self.by_id: dict[str, dict] = {}
        self.fail = 0

    def ingest(self, m):
        if m["id"] in self.by_id:
            return
        rec = dict(m)
        rec["t"] = _ts(m["ts"])
        self.by_id[m["id"]] = rec
        self.pending.append(rec)

    def scene(self, *a):
        pass

    def tick(self, now_ts):
        ready = [m for m in self.pending if m["t"] <= now_ts - self.lag]
        self._process(ready)

    def flush(self):
        self._process(list(self.pending))

    def _process(self, ready):
        groups: dict[tuple, list[dict]] = {}
        for m in ready:
            groups.setdefault((m["user_id"], m["character_id"]), []).append(m)
        for (u, c), seg in groups.items():
            q = " ".join(m["text"] for m in seg)
            mine = {i for i, v in self.mems.items() if v["user"] == u}
            ranked, _, _ = self.index.search(u, q, mine, k=10, mode="dense")
            ranked = ranked[:10]
            existing = [{"id": i, "text": self.mems[i]["text"]} for i, _ in ranked[:10]]
            payload = {"now": seg[-1]["ts"][:10],
                       "conversation": [{"n": k, "role": "user" if m["speaker"] == "user" else "assistant",
                                         "content": m["text"]} for k, m in enumerate(seg)],
                       "memories": existing}
            try:
                out = self.llm.call_json(purpose="naive", prompt_version=NAIVE_VERSION, system=NAIVE_SYSTEM,
                                         payload=payload, schema=NAIVE_SCHEMA, message_ids=[m["id"] for m in seg],
                                         key_payload={k: v for k, v in payload.items() if k != "memories"})
            except LLMUnavailable:
                self.fail += 1
                continue
            for o in out["ops"]:
                src = [seg[o["msg"]]["id"]] if 0 <= o["msg"] < len(seg) else [m["id"] for m in seg]
                if o["op"] == "ADD" and o["text"]:
                    i = "nv_" + __import__("hashlib").sha1(f"{u}|{src}|{o['text']}|{seg[-1]['t']}".encode()).hexdigest()[:12]
                    while i in self.mems:
                        i += "x"
                    self.mems[i] = {"user": u, "text": o["text"], "sources": src, "t": seg[-1]["t"]}
                    self.index.upsert(u, i, o["text"])
                elif o["op"] == "UPDATE" and o["id"] in self.mems:
                    self.mems[o["id"]]["text"] = o["text"]
                    self.mems[o["id"]]["sources"] = self.mems[o["id"]]["sources"] + src
                    self.index.upsert(u, o["id"], o["text"])
                elif o["op"] == "DELETE" and o["id"] in self.mems:
                    del self.mems[o["id"]]
                    self.index.remove(u, o["id"])
            for m in seg:
                self.pending.remove(m)

    def control(self, action, target, ts, new_text=None, share_with=None):
        for i, v in list(self.mems.items()):
            if target in v["sources"]:
                if action in ("delete", "forget"):
                    del self.mems[i]
                    self.index.remove(v["user"], i)
                elif action == "edit":
                    v["text"] = new_text or v["text"]
                    self.index.upsert(v["user"], i, v["text"])

    def recall(self, user, char, text, now, scene, budget, k=8):
        t0 = time.perf_counter()
        nt = _ts(now)
        mine = {i for i, v in self.mems.items() if v["user"] == user and v["t"] <= nt}
        ranked, _, _ = self.index.search(user, text, mine, k=20, mode="dense")
        cards, used = [], 0
        for i, _ in ranked[:k]:
            v = self.mems[i]
            c = {"id": i, "type": "memory", "section": "relevant", "text": v["text"], "quote": "", "subject": "user",
                 "sources": v["sources"], "scope": "user", "rendered": f"- {v['text']}"}
            n = count_tokens(c["rendered"])
            if used + n > budget:
                break
            used += n
            cards.append(c)
        return {"cards": cards, "has_relevant": bool(cards), "tokens": used,
                "timings": {"total_ms": (time.perf_counter() - t0) * 1000}}

    def claims_view(self, user):
        return [{"id": i, "text": v["text"], "sources": v["sources"], "subject": "user", "scope": "user",
                 "current": True, "event_date": None} for i, v in self.mems.items() if v["user"] == user]
