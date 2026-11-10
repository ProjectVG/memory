import itertools
from datetime import datetime, timedelta, timezone

KST = timezone(timedelta(hours=9))

import pytest

from memlab.embed import HashEmbedder
from memlab.engine import Config, MemoryEngine
from memlab.llm import FakeLLM
from memlab.store import Store


def mem(source, quote, text=None, subject="user", evidence="stated", kind="fact", time_expr=None, event_date=None,
        valid_until=None, importance=2, emotional=False, pending=False, same_as=None, replaces=None):
    return {"source_msg": source, "quote": quote, "text": text or f"사용자는 {quote}", "subject": subject,
            "evidence": evidence, "kind": kind, "time_expr": time_expr, "event_date": event_date,
            "valid_until": valid_until, "importance": importance, "emotional": emotional,
            "pending_outcome": pending, "same_as": same_as, "replaces": replaces or []}


class Script:
    """Fake extractor. script[msg_id] = list of memory dicts | callable(payload)->list.
    Messages not in the script: user messages produce one memory quoting the whole text."""

    def __init__(self):
        self.script = {}
        self.frames = {}
        self.requests = {}
        self.auto = True

    def __call__(self, purpose, payload):
        mems, frames, reqs = [], [], []
        for m in payload["new_messages"]:
            mid = m["id"]
            if mid in self.script:
                v = self.script[mid]
                mems.extend(v(payload) if callable(v) else v)
            elif self.auto and m["speaker"] == "user":
                mems.append(mem(mid, m["text"]))
            if mid in self.frames:
                frames.append({"msg_id": mid, **self.frames[mid]})
            if mid in self.requests:
                r = self.requests[mid]
                reqs.append({"source_msg": mid, **(r(payload) if callable(r) else r)})
        return {"frames": frames, "memories": mems, "requests": reqs}


_counter = itertools.count()


class Harness:
    def __init__(self, cfg=None, embedder=None):
        self.script = Script()
        self.llm = FakeLLM(self.script)
        self.store = Store(":memory:")
        self.eng = MemoryEngine(self.store, self.llm, embedder or HashEmbedder(), cfg or Config(dense_floor=0.15, bm25_floor=0.1))
        self.t = datetime(2026, 9, 1, 21, 0, tzinfo=KST)

    def _advance(self, day=None):
        if day is not None:
            base = datetime(2026, 9, 1, 21, 0, tzinfo=KST) + timedelta(days=day - 1)
            if base > self.t:
                self.t = base
        self.t += timedelta(minutes=1)
        return self.t.isoformat()

    def say(self, text, speaker="user", user="u1", char="c1", day=None, mid=None, process=True):
        ts = self._advance(day)
        mid = mid or f"m{next(_counter)}"
        self.eng.ingest({"id": mid, "user_id": user, "character_id": char, "ts": ts,
                         "speaker": speaker, "text": text, "device": "phone"})
        if process:
            self.eng.process_pending()
        return mid

    def recall(self, text, user="u1", char="c1", day=None, scene=None, budget=700):
        ts = self._advance(day)
        return self.eng.recall({"user_id": user, "character_id": char, "text": text, "now": ts,
                                "scene": scene, "budget_tokens": budget})


def sources(res, section=None):
    return {s for cd in res["cards"] if section is None or cd["section"] == section for s in cd["sources"]}


@pytest.fixture
def h():
    return Harness()
