"""MemoryEngine — the memory component.

Layers:
  1. Evidence layer (deterministic, at ingest): message stored with speaker/time/frame; searchable at once.
  2. Interpretation layer (LLM, async via process_pending): one-claim memories with verbatim quotes,
     validated by code before they are stored.
  3. Policy gate (deterministic, at recall): scope/scene/supersede/expiry/archive/suppression as filters.

Public API (contract for other components; see docs/04-interfaces.md):
  ingest(msg) / scene_signal(...) / process_pending(until_ts) / recall(req) / feedback(recall_id, used)
  list_memories / evidence_of / edit / lock / archive / restore / delete / forget / share / export / delete_user
  control_by_message(action, message_id, ...) / triggers(user, character, now) / lookup(id) / rebuild_index()
"""
from __future__ import annotations

import json
import logging
import math
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone

from . import extract as X
from . import frame as F
from . import timeparse as T
from .embed import Embedder
from .index import SearchIndex
from .llm import LLMUnavailable
from .policy import Ctx, claim_visible, evidence_visible
from .store import Store
from .textnorm import lsh_bits, lsh_cos
from .textnorm import (containment, fingerprint_tokens, hmac_tokens, jaccard, looks_like_credential, norm,
                       quote_in, tokens_kiwi)

log = logging.getLogger("memlab.engine")
KST = timezone(timedelta(hours=9))
CORE_KINDS = {"address", "boundary"}
USER_SUBJECTS = {"user", "pair"}


@dataclass
class Config:
    evidence_layer: bool = True          # D1: search raw user utterances too
    policy_mode: str = "filter"          # filter | soft | none
    quote_check: bool = True             # verbatim quote must exist in source message
    speaker_check: bool = True           # user facts only from user messages, char_self only from character
    frame_mode: str = "state"            # state | per_message | none
    tokenizer: str = "kiwi"              # kiwi | char3 | char2
    search_mode: str = "hybrid"          # hybrid | bm25 | dense
    decay: bool = True                   # D7: trivial old memories rank lower (rank only, never filter)
    time_mode: str = "hybrid"            # hybrid | rule | llm
    supersede: bool = True
    budget_tokens: int = 700
    upcoming_days: int = 3
    dense_floor: float = 0.50            # relevance gate for semantic score (calibrated on dev)
    bm25_floor: float = 4.0              # relevance gate for keyword score
    max_relevant: int = 8
    purge_llm_cache: bool = True         # ML-04: delete cached LLM responses that read a deleted message.
                                         # Eval sets False so synthetic runs replay exactly (docs/12-reproduce.md).
    rerank: bool = True                  # cross-encoder relevance gate when a reranker is provided
    rerank_k: int = 12                   # candidates (after RRF) sent to the reranker
    rerank_floor: float = -9.3           # dev-calibrated: never-said questions <= -9.47, gold median -4.9
    context_msgs: int = 6
    existing_k: int = 12
    suppress_jaccard: float = 0.45
    suppress_contain: float = 0.6
    semantic_suppress: bool = True       # D4: keyed embedding signature catches paraphrased repeats
    suppress_cos: float = 0.68           # dev: paraphrased repeats 0.70-0.75, unrelated facts max 0.66
    include_candidates: bool = True
    evidence_when_claimed: bool = False  # evidence layer covers only utterances with no current claim
    open_days: int = 14                  # pending outcomes ('면접 봤어, 결과 기다려') stay in an 'open' section
    persona_check: bool = True           # MW-19: drop character self-memories that contradict the character's
                                         # setting. Active only for characters registered with set_persona().
    name: str = "proposed"


def _parse_ts(s) -> datetime:
    if isinstance(s, datetime):
        return s
    if isinstance(s, (int, float)):
        return datetime.fromtimestamp(s, KST)
    return datetime.fromisoformat(s)


def _valid_date(s) -> str | None:
    """Accept only real YYYY-MM-DD dates from the model; anything else becomes None."""
    if not isinstance(s, str):
        return None
    try:
        return date.fromisoformat(s[:10]).isoformat()
    except ValueError:
        return None


def _uid(p: str) -> str:
    return f"{p}_{uuid.uuid4().hex[:16]}"


_ENC = None


def count_tokens(s: str) -> int:
    global _ENC
    if _ENC is None:
        try:
            import tiktoken
            _ENC = tiktoken.get_encoding("o200k_base")
        except Exception:  # noqa: BLE001
            _ENC = False
    if _ENC:
        return len(_ENC.encode(s))
    return max(1, len(s) // 2)


EVID_LABEL = {"stated": "직접 말함", "agreed": "둘이 합의", "roleplay": "롤플레이", "inferred": "추측",
              "char_self": "캐릭터 자신", "user_edit": "사용자가 고침", "raw": "원문"}
EPISODIC_CUE = ("무슨 얘기", "뭔 얘기", "무슨 이야기", "뭐 했", "뭐했", "뭐라고 했", "뭐 있었", "어땠", "뭐 얘기", "얘기했",
                "이야기했", "있었던 일", "뭐였", "기억나")
PAST_CUE = ("예전에", "전에는", "원래", "옛날에", "처음에", "그 전에", "전엔")


class MemoryEngine:
    def __init__(self, store: Store, llm, embedder: Embedder | None, cfg: Config | None = None,
                 extract_embedder: Embedder | None = None, reranker=None):
        self.store = store
        self.reranker = reranker
        self.llm = llm
        self.personas: dict[str, dict] = {}  # character_id -> {"name", "facts": [...]} (set_persona)
        self.cfg = cfg or Config()
        self.embedder = embedder
        self.index = SearchIndex(embedder if self.cfg.search_mode != "bm25" else None, self.cfg.tokenizer)
        # Extractor context index: claims only, fixed tokenizer/embedder, so recall-side settings never change
        # what the extractor sees (retrieval ablations reuse the same cached LLM outputs).
        self.xindex = SearchIndex(extract_embedder or embedder, "kiwi")
        self.metrics: dict = {"rejected": Counter(), "accepted": 0, "reinforced": 0, "superseded": 0,
                              "extract_calls": 0, "extract_fail": 0, "extract_seconds": 0.0,
                              "frame_corrections": 0, "requests": Counter()}
        self._fp_cache: dict[str, set[str]] = {}
        self.rebuild_index()

    # ======================================================================= ingest
    def ingest(self, msg: dict) -> bool:
        """msg: id, user_id, character_id, ts (ISO), speaker, text, device?, room_id?, scene_id? (explicit)"""
        t0 = time.perf_counter()
        dt = _parse_ts(msg["ts"])
        u, c = msg["user_id"], msg["character_id"]
        st = self.store.frame(u, c)
        in_scene, scene_id, src = False, st["scene_id"], "none"
        if st["explicit"]:
            in_scene, src = st["scene_id"] is not None, "explicit"
        elif self.cfg.frame_mode != "none":
            cue = F.cue(msg["text"])
            if cue == "start" and st["scene_id"] is None:
                scene_id = f"auto-{msg['id']}"
                self.store.add_scene(scene_id, u, c, dt.timestamp(), False, msg["id"])
                self.store.set_frame_state(u, c, scene_id, False)
                in_scene, src = True, "cue"
            elif cue == "end" and st["scene_id"] is not None:
                self.store.end_scene(st["scene_id"], dt.timestamp())
                self.store.set_frame_state(u, c, None, False)
                in_scene, scene_id, src = False, None, "cue"
            elif cue == "ooc":
                in_scene, src = False, "cue"
            else:
                in_scene = st["scene_id"] is not None
                src = "state" if in_scene else "none"
        rec = {"id": msg["id"], "user_id": u, "character_id": c, "ts": dt.timestamp(), "ts_iso": dt.isoformat(),
               "speaker": msg["speaker"], "text": msg["text"], "device": msg.get("device"),
               "room_id": msg.get("room_id"), "scene_id": scene_id if in_scene else None, "in_scene": in_scene,
               "frame_source": src}
        if not self.store.insert_message(rec):
            return False  # duplicate delivery (MI-01 / CONV-05)
        if self.cfg.evidence_layer:
            self._index_evidence(self.store.message(msg["id"]))
        self.metrics.setdefault("ingest_ms", []).append((time.perf_counter() - t0) * 1000)
        return True

    def scene_signal(self, user_id: str, character_id: str, action: str, scene_id: str, ts) -> None:
        """Explicit scene start/end from UI or response side (authoritative)."""
        t = _parse_ts(ts).timestamp()
        if action == "start":
            self.store.add_scene(scene_id, user_id, character_id, t, True, None)
            self.store.set_frame_state(user_id, character_id, scene_id, True)
        else:
            self.store.end_scene(scene_id, t)
            self.store.set_frame_state(user_id, character_id, None, False)

    def _evidence_doc_text(self, m: dict) -> str | None:
        if m["speaker"] == "character" and not m["in_scene"]:
            return None  # character talk is not evidence about the user; kept only for scene continuity
        t = m["text"].replace("␡", " ").strip()
        return t if len(t) >= 2 else None

    def _index_evidence(self, m: dict) -> None:
        if not m:
            return
        did = "ev:" + m["id"]
        txt = self._evidence_doc_text(m)
        if txt is None:
            self.index.remove(m["user_id"], did)
        else:
            self.index.upsert(m["user_id"], did, txt)

    def _index_claim(self, c: dict) -> None:
        self.index.upsert(c["user_id"], c["id"], c["text"] + " " + c["quote"])
        self.xindex.upsert(c["user_id"], c["id"], c["text"] + " " + c["quote"])

    def rebuild_index(self) -> None:
        """Rebuild derived search data from the store (MQ-05)."""
        users = [r[0] for r in self.store.conn.execute("SELECT DISTINCT user_id FROM messages")]
        for u in list(self.index.users):
            self.index.drop_user(u)
        for u in list(self.xindex.users):
            self.xindex.drop_user(u)
        for u in users:
            if self.cfg.evidence_layer:
                for m in self.store.messages(u):
                    self._index_evidence(m)
            for c in self.store.claims(u):
                self._index_claim(c)

    # ======================================================================= extraction
    def process_pending(self, until_ts: float | None = None, user_id: str | None = None,
                        max_batch: int = 12) -> int:
        """Run the interpretation layer over unprocessed messages. Failures leave messages pending (MQ-03)."""
        pending = self.store.pending_messages(user_id, until_ts)
        groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for m in pending:
            groups[(m["user_id"], m["character_id"])].append(m)
        done = 0
        for (u, c), msgs in groups.items():
            for i in range(0, len(msgs), max_batch):
                seg = msgs[i:i + max_batch]
                try:
                    self._extract_segment(u, c, seg)
                    self.store.mark_processed([m["id"] for m in seg], True)
                    done += len(seg)
                except LLMUnavailable:
                    self.metrics["extract_fail"] += 1
                    self.store.mark_processed([m["id"] for m in seg], False)
                    break
        return done

    def _related_existing(self, u: str, c: str, seg: list[dict], today: date) -> list[dict]:
        ctx = Ctx(u, c, None, today, "current")
        sup = self._superseded_set(u)
        vis = {}
        for cl in self.store.claims(u, include_archived=False):
            ok, _, _ = claim_visible(cl, ctx, sup, "filter")
            if ok or (cl["scope"] == "scene" and cl["character_id"] == c and cl["id"] not in sup):
                vis[cl["id"]] = cl
        if not vis:
            return []
        q = " ".join(m["text"] for m in seg if m["speaker"] == "user") or seg[-1]["text"]
        ranked, _, _ = self.xindex.search(u, q, set(vis), k=self.cfg.existing_k)
        out = [vis[i] for i, _ in ranked[:self.cfg.existing_k]]
        for cl in vis.values():  # core memories always visible to the extractor (needed for conflicts)
            if cl["kind"] in CORE_KINDS and cl not in out:
                out.append(cl)
        return out

    def _extract_segment(self, u: str, c: str, seg: list[dict]) -> None:
        t0 = time.perf_counter()
        last_dt = _parse_ts(seg[-1]["ts_iso"])
        today = last_dt.date()
        prior = [m for m in self.store.messages(u, c, until=seg[0]["ts"]) if m["id"] not in {s["id"] for s in seg}]
        prior = prior[-self.cfg.context_msgs:]
        existing = self._related_existing(u, c, seg, today)
        st = self.store.frame(u, c)
        frame_in = bool(self.store.message(seg[0]["id"])["in_scene"]) if self.cfg.frame_mode == "state" else False
        char = {"id": c}
        payload = {
            "now": X.fmt_dt(last_dt),
            "character": char,
            "frame": {"in_scene": frame_in} if self.cfg.frame_mode == "state" else {"in_scene": None},
            "context": [{"id": m["id"], "speaker": m["speaker"], "text": m["text"],
                         **({"in_scene": bool(m["in_scene"])} if self.cfg.frame_mode == "state" else {})}
                        for m in prior],
            "new_messages": [{"id": m["id"], "ts": X.fmt_dt(_parse_ts(m["ts_iso"])), "speaker": m["speaker"],
                              "text": m["text"]} for m in seg],
            "existing": [{"id": e["id"], "text": e["text"], "kind": e["kind"], "event_date": e["event_date"]}
                         for e in existing],
        }
        ids = [m["id"] for m in prior] + [m["id"] for m in seg]
        tl = time.perf_counter()
        # Cache identity excludes the 'existing' list: it comes from float retrieval scores that can differ
        # slightly across processes, which made cached responses unreplayable. Responses are still validated
        # against the CURRENT existing ids (unknown targets are rejected).
        out = self.llm.call_json(purpose="extract", prompt_version=X.PROMPT_VERSION, system=X.SYSTEM,
                                 payload=payload, schema=X.SCHEMA, message_ids=ids,
                                 key_payload={k: v for k, v in payload.items() if k != "existing"})
        self.metrics["extract_calls"] += 1
        self.metrics["extract_seconds"] += time.perf_counter() - tl
        self._apply_frames(u, c, seg, out.get("frames", []), st)
        seg_now = {m["id"]: self.store.message(m["id"]) for m in seg}
        existing_ids = {e["id"] for e in existing}
        mems = out.get("memories", [])
        blocked = self._persona_conflicts(c, mems, seg_now)
        for i, mem in enumerate(mems):
            if i in blocked:
                self._reject(blocked[i])
                continue
            self._apply_memory(u, c, mem, seg_now, existing_ids)
        for req in out.get("requests", []):
            self._apply_request(u, c, req, seg_now, existing_ids)
        self.metrics.setdefault("extract_ms", []).append((time.perf_counter() - t0) * 1000)

    # ---- persona check (MW-19) ----
    def set_persona(self, character_id: str, persona: dict | None) -> None:
        """Register the character's fixed setting: {"name": str, "facts": [str, ...]}. None unregisters.
        Character self-memories that contradict it are not created (MW-19). Kept in memory only: the caller
        (the persona component) owns the setting and passes it at start-up."""
        if persona and persona.get("facts"):
            self.personas[character_id] = {"name": persona.get("name", character_id), "facts": list(persona["facts"])}
        else:
            self.personas.pop(character_id, None)

    def _check_persona(self, c: str, items: list[dict], message_ids: list[str]) -> dict[int, dict]:
        """items: [{"text", "quote"}]. Returns {index: result} for every item. Raises LLMUnavailable."""
        persona = self.personas[c]
        payload = {"character": persona,
                   "claims": [{"i": i, "text": it["text"], "quote": it.get("quote", "")} for i, it in enumerate(items)]}
        out = self.llm.call_json(purpose="persona_check", prompt_version=X.PERSONA_PROMPT_VERSION,
                                 system=X.PERSONA_SYSTEM, payload=payload, schema=X.PERSONA_SCHEMA,
                                 message_ids=message_ids)
        self.metrics["persona_check_calls"] = self.metrics.get("persona_check_calls", 0) + 1
        return {r["i"]: r for r in out.get("results", []) if isinstance(r.get("i"), int)}

    def _persona_conflicts(self, c: str, mems: list[dict], seg: dict[str, dict]) -> dict[int, str]:
        """Indices of proposed character self-memories to drop, with the reject reason."""
        if not (self.cfg.persona_check and c in self.personas):
            return {}
        idx = [i for i, m in enumerate(mems)
               if (m.get("subject") == "character" or m.get("evidence") == "char_self")
               and (seg.get(m.get("source_msg")) or {}).get("speaker") == "character"]
        if not idx:
            return {}
        items = [mems[i] for i in idx]
        try:
            res = self._check_persona(c, items, sorted({m["source_msg"] for m in items}))
        except LLMUnavailable:
            # Fail closed for character self-memories only: losing one is cheap, keeping a contradiction is not.
            return {i: "persona_check_unavailable" for i in idx}
        return {i: "contradicts_persona" for k, i in enumerate(idx) if res.get(k, {}).get("verdict") == "contradicts"}

    def recheck_persona(self, user_id: str, character_id: str, ts=None, dry_run: bool = False) -> list[dict]:
        """Re-check active character self-memories against the current setting (CHAR-04: the setting changed).
        Contradicting ones are archived (reason 'contradicts_persona', actor 'auto'; restorable), never deleted."""
        if character_id not in self.personas:
            return []
        sup = self._superseded_set(user_id)
        cands = [cl for cl in self.store.claims(user_id, character_id, include_archived=False)
                 if cl["subject"] == "character" and cl["evidence"] == "char_self" and cl["id"] not in sup
                 and not cl["locked"] and not cl["user_edited"]]
        if not cands:
            return []
        res = self._check_persona(character_id, [dict(text=cl["text"], quote=cl["quote"]) for cl in cands],
                                  sorted({cl["source_msg"] for cl in cands if cl["source_msg"]}))
        hits = []
        for k, cl in enumerate(cands):
            r = res.get(k, {})
            if r.get("verdict") == "contradicts":
                hits.append({"id": cl["id"], "text": cl["text"], "conflict": r.get("conflict", "")})
                if not dry_run:
                    self.archive(cl["id"], reason="contradicts_persona", ts=ts, actor="auto")
        return hits

    # ---- frames ----
    def _apply_frames(self, u, c, seg, frames, st) -> None:
        if self.cfg.frame_mode == "none":
            return
        fmap = {f["msg_id"]: f for f in frames}
        explicit = bool(self.store.frame(u, c)["explicit"])
        for m in seg:
            cur = self.store.message(m["id"])
            if explicit or cur["frame_source"] == "explicit":
                continue
            f = fmap.get(m["id"])
            if f is None:
                continue
            fs = self.store.frame(u, c)
            if self.cfg.frame_mode == "state":
                sig = f["signal"]
                if sig == "start" or (f["in_scene"] and fs["scene_id"] is None and sig != "ooc"):
                    sid = fs["scene_id"]
                    if sid is None:
                        sid = f"auto-{m['id']}"
                        self.store.add_scene(sid, u, c, m["ts"], False, m["id"])
                        self.store.set_frame_state(u, c, sid, False)
                    new = (True, sid)
                elif sig == "end":
                    if fs["scene_id"]:
                        self.store.end_scene(fs["scene_id"], m["ts"])
                    new = (bool(f["in_scene"]), fs["scene_id"] if f["in_scene"] else None)
                    self.store.set_frame_state(u, c, None, False)
                elif sig == "ooc":
                    new = (False, None)
                else:
                    if not f["in_scene"] and fs["scene_id"] is not None:
                        self.store.end_scene(fs["scene_id"], m["ts"])
                        self.store.set_frame_state(u, c, None, False)
                        new = (False, None)
                    else:
                        new = (bool(f["in_scene"]), fs["scene_id"] if f["in_scene"] else None)
            else:  # per_message: no carried state, each message judged alone
                if f["in_scene"]:
                    prev = self.store.messages(u, c, until=m["ts"] - 1e-6)[-1:]
                    sid = prev[0]["scene_id"] if prev and prev[0]["in_scene"] else f"auto-{m['id']}"
                    if not prev or not prev[0]["in_scene"]:
                        self.store.add_scene(sid, u, c, m["ts"], False, m["id"])
                    new = (True, sid)
                else:
                    new = (False, None)
            if (bool(cur["in_scene"]), cur["scene_id"]) != new:
                self.metrics["frame_corrections"] += 1
                self.store.set_frame(m["id"], new[0], new[1], "llm")
                if self.cfg.evidence_layer:
                    self._index_evidence(self.store.message(m["id"]))

    # ---- memories ----
    def _reject(self, reason: str) -> None:
        self.metrics["rejected"][reason] += 1

    def _resolve_time(self, mem: dict, src: dict) -> tuple[str | None, str | None]:
        llm_date = mem.get("event_date")
        rule = T.resolve(mem["time_expr"], _parse_ts(src["ts_iso"]), src["text"]) if mem.get("time_expr") else None
        if self.cfg.time_mode == "llm":
            return llm_date, None
        if self.cfg.time_mode == "rule":
            return (rule.start.isoformat(), None if rule.is_point else rule.end.isoformat()) if rule else (None, None)
        if rule:
            return rule.start.isoformat(), (None if rule.is_point else rule.end.isoformat())
        return llm_date, None

    def _fp(self, u: str, text: str, sem_text: str | None = None) -> set[str]:
        """Keyed fingerprint: HMAC'd content tokens + keyed random-hyperplane signature of the embedding.
        No plaintext or raw vector is kept; deleting the user's key makes every fingerprint meaningless."""
        fp = hmac_tokens(self.store.user_key(u), fingerprint_tokens(text))
        if self.cfg.semantic_suppress and self.embedder is not None:
            try:
                v = self.embedder.encode([sem_text or text], "passage")[0]
                fp.add("L:" + lsh_bits(self.store.user_key(u), v, 1024))
            except Exception:  # noqa: BLE001  (embedder down: token fingerprint only)
                pass
        return fp

    def _suppressed(self, u: str, fp: set[str], sups: list[dict] | None = None) -> dict | None:
        lsh = next((x for x in fp if x.startswith("L:")), None)
        toks = {x for x in fp if not x.startswith("L:")}
        for s in sups if sups is not None else self.store.suppressions(u):
            st = {x for x in s["fp"] if not x.startswith("L:")}
            if jaccard(toks, st) >= self.cfg.suppress_jaccard or containment(st, toks) >= self.cfg.suppress_contain:
                return s
            sl = next((x for x in s["fp"] if x.startswith("L:")), None)
            if lsh and sl and lsh_cos(lsh[2:], sl[2:]) >= self.cfg.suppress_cos:
                return s
        return None

    def _apply_memory(self, u: str, c: str, mem: dict, seg: dict[str, dict], existing_ids: set[str]) -> None:
        mem = dict(mem, event_date=_valid_date(mem.get("event_date")), valid_until=_valid_date(mem.get("valid_until")))
        if "relation" in mem:
            rel, tgt = mem["relation"], mem.get("target")
            mem = dict(mem, same_as=tgt if rel == "same" else None, replaces=[tgt] if rel == "update" and tgt else [])
        src = seg.get(mem["source_msg"])
        if src is None:
            return self._reject("source_not_in_segment")
        span = quote_in(mem["quote"], src["text"])
        if self.cfg.quote_check and span is None:
            return self._reject("quote_not_found")
        subj, ev = mem["subject"], mem["evidence"]
        if self.cfg.speaker_check:
            if subj in USER_SUBJECTS and src["speaker"] != "user":
                return self._reject("user_fact_from_character")
            if (subj == "character" or ev == "char_self") and src["speaker"] != "character":
                return self._reject("char_self_from_user")
        if subj == "other" and mem["kind"] == "preference":
            return self._reject("third_party_preference")
        if subj in USER_SUBJECTS and mem.get("modality") in ("hypothetical", "generic"):
            return self._reject("modality_" + mem["modality"])
        if looks_like_credential(mem["quote"]) or looks_like_credential(mem["text"]):
            return self._reject("credential")
        fp = self._fp(u, mem["text"] + " " + mem["quote"], mem["quote"])
        if self._suppressed(u, fp):
            self.metrics.setdefault("suppressed_msgs", []).append(src["id"])
            return self._reject("suppressed")
        # frame decides scope (code, not model)
        scope, scene_id = "relationship", None
        if src["in_scene"] or ev == "roleplay":
            scope, scene_id, ev = "scene", src["scene_id"] or f"auto-{src['id']}", "roleplay"
        status = "candidate" if ev == "inferred" else "active"
        # dedupe / reinforce
        same = mem.get("same_as")
        if same and same in existing_ids:
            old = self.store.claim(same)
            if old and old["user_id"] == u:
                self.store.add_source(same, src["id"], *(span or (None, None)))
                self.store.update_claim(same, reinforced=old["reinforced"] + 1,
                                        importance=max(old["importance"], mem["importance"]))
                self.store.log_op(u, "extractor", "reinforce", same, "same_as", ts=src["ts"])
                self.metrics["reinforced"] += 1
                return
        # exact-duplicate check via an indexed lookup (was a scan of every claim: O(N^2) write cost at scale)
        dup = self.store.conn.execute(
            "SELECT id FROM claims WHERE user_id=? AND character_id=? AND scope=? AND status!='archived' "
            "AND (text=? OR text=?) LIMIT 1", (u, c, scope, mem["text"], norm(mem["text"]))).fetchone()
        if dup:
            self.store.add_source(dup[0], src["id"], *(span or (None, None)))
            self.metrics["reinforced"] += 1
            return
        ev_date, ev_end = self._resolve_time(mem, src)
        valid_until = mem.get("valid_until")
        if mem["kind"] == "state" and not valid_until and ev_end:
            valid_until = ev_end
        rec = {"user_id": u, "character_id": c, "scope": scope, "scene_id": scene_id, "subject": subj,
               "kind": mem["kind"], "evidence": ev, "text": mem["text"][:200], "quote": mem["quote"],
               "source_msg": src["id"], "q_start": span[0] if span else None, "q_end": span[1] if span else None,
               "event_date": ev_date, "event_end": ev_end, "valid_until": valid_until,
               "time_expr": mem.get("time_expr"), "llm_event_date": mem.get("event_date"),
               "importance": float(mem["importance"]), "emotional": bool(mem["emotional"]),
               "pending_outcome": bool(mem["pending_outcome"]), "status": status, "created_ts": src["ts"],
               "created_by": "extractor", "version": X.PROMPT_VERSION}
        targets = []
        if self.cfg.supersede:
            for oid in mem.get("replaces") or []:
                old = self.store.claim(oid)
                if not old or oid not in existing_ids or old["user_id"] != u:
                    self._reject("replace_unknown_target")
                    continue
                if old["locked"] or old["user_edited"]:
                    rec["status"] = "candidate"  # MW-15: user-owned memory wins; new one awaits confirmation
                    self.store.log_op(u, "extractor", "conflict_locked", oid, "locked_or_user_edited", ts=src["ts"])
                    continue
                if src["speaker"] != "user":
                    self._reject("replace_from_character")
                    continue
                targets.append(oid)
        cid = self.store.insert_claim(rec, [(src["id"], rec["q_start"], rec["q_end"])])
        for oid in targets:
            self.store.add_supersede(cid, oid, src["ts"], "extractor")
            self.store.log_op(u, "extractor", "supersede", oid, "replaced_by:" + cid, ts=src["ts"])
            self.metrics["superseded"] += 1
        self.store.log_op(u, "extractor", "create", cid, None, ts=src["ts"])
        self.metrics["accepted"] += 1
        self._index_claim(self.store.claim(cid))

    def _apply_request(self, u, c, req, seg, existing_ids) -> None:
        src = seg.get(req["source_msg"])
        if src is None or src["speaker"] != "user":
            return
        self.metrics["requests"][req["type"]] += 1
        tgts = [t for t in req.get("target_ids", []) if t in existing_ids]
        ts = src["ts"]
        if req["type"] == "forget":
            if not tgts:
                self.store.log_op(u, "extractor", "forget_unresolved", src["id"], "no_target", ts=ts)
            for t in tgts:
                self.forget(t, ts, actor="user_chat")
        else:
            for t in tgts:
                cl = self.store.claim(t)
                if cl:
                    self.store.update_claim(t, importance=3.0)
                    self.store.log_op(u, "user_chat", "remember", t, None, ts=ts)
            # re-allow previously forgotten content the user now asks to remember (MW-14 exception)
            fp = self._fp(u, src["text"])
            for s in self.store.suppressions(u):
                if self._suppressed(u, fp, [s]) is not None or containment(s["fp"], fp) >= 0.5:
                    self.store.deactivate_suppression(s["id"])
                    self.store.log_op(u, "user_chat", "unsuppress", s["id"], None, ts=ts)
                    for cl in self.store.claims(u):
                        if cl["status"] == "archived" and cl["archived_reason"] == "forget" and \
                                containment(s["fp"], self._fp(u, cl["text"] + " " + cl["quote"])) >= 0.7:
                            self.restore(cl["id"], ts, actor="user_chat")

    # ======================================================================= policy helpers
    def _superseded_set(self, u: str, claims_list: list[dict] | None = None) -> set[str]:
        sup = set()
        claims = {cl["id"]: cl for cl in (claims_list if claims_list is not None else self.store.claims(u))}
        for old, news in self.store.superseded_by(u).items():
            if any(claims.get(n, {}).get("status") == "active" for n in news):
                sup.add(old)
        return sup

    def _msg_fp(self, u: str, m: dict) -> set[str]:
        key = m["id"] + "|" + str(m["redacted"])
        if key not in self._fp_cache:
            self._fp_cache[key] = self._fp(u, m["text"])
        return self._fp_cache[key]

    def _visible_sets(self, ctx: Ctx, time_range: tuple[float, float] | None = None):
        u = ctx.user_id
        claims = self.store.claims(u)
        sup = self._superseded_set(u, claims)
        all_src = self.store.all_sources(u)
        cvis: dict[str, tuple[dict, list[str], float]] = {}
        noncurrent_by_msg: dict[str, list[bool]] = defaultdict(list)
        for cl in claims:
            if cl["status"] == "candidate" and not self.cfg.include_candidates:
                continue
            ok, tags, w = claim_visible(cl, ctx, sup, self.cfg.policy_mode)
            cur_ok, _, _ = claim_visible(cl, Ctx(u, cl["character_id"], cl.get("scene_id"), ctx.today, "current"), sup, "filter")
            for mid in all_src.get(cl["id"], []):
                noncurrent_by_msg[mid].append(not cur_ok)
            if ok:
                if time_range and not self._claim_in_range(cl, time_range):
                    continue
                cvis[cl["id"]] = (cl, tags, w)
        evis: dict[str, tuple[dict, float]] = {}
        if self.cfg.evidence_layer:
            sups = self.store.suppressions(u)
            msgs = self.store.messages(u) if self.cfg.policy_mode != "filter" else self.store.messages(u, ctx.character_id)
            for m in msgs:
                if self._evidence_doc_text(m) is None:
                    continue
                if time_range and not (time_range[0] <= m["ts"] <= time_range[1]):
                    continue
                flags = noncurrent_by_msg.get(m["id"])
                if flags and not all(flags) and not self.cfg.evidence_when_claimed:
                    continue  # a current claim already carries this utterance (with its quote)
                all_nc = bool(flags) and all(flags)
                suppressed = bool(sups) and self._suppressed(u, self._msg_fp(u, m), sups) is not None
                ok, w = evidence_visible(m, ctx, all_nc, suppressed, self.cfg.policy_mode)
                if ok:
                    evis["ev:" + m["id"]] = (m, w)
        return cvis, evis, sup

    @staticmethod
    def _claim_in_range(cl: dict, rng: tuple[float, float]) -> bool:
        d = cl.get("event_date")
        if d:
            t = datetime.fromisoformat(d).replace(tzinfo=KST).timestamp()
            if rng[0] - 86400 <= t <= rng[1] + 86400:
                return True
        return rng[0] <= cl["created_ts"] <= rng[1]

    # ======================================================================= recall
    def recall(self, req: dict) -> dict:
        """req: user_id, character_id, text, now (ISO), scene ('resume'|scene_id|None), budget_tokens?"""
        T0 = time.perf_counter()
        u, c = req["user_id"], req["character_id"]
        now = _parse_ts(req["now"])
        today = now.date()
        budget = req.get("budget_tokens", self.cfg.budget_tokens)
        scene_id = None
        if req.get("scene"):
            scenes = self.store.scenes(u, c)
            ids = {s["scene_id"] for s in scenes}
            if req["scene"] in ids:
                scene_id = req["scene"]
            elif scenes:
                scene_id = scenes[-1]["scene_id"]
        text = req["text"]
        # time / past detection
        mode, time_range = "current", None
        found = T.find(text, now)
        if found and any(k in text for k in EPISODIC_CUE):
            tv = found[0][1]
            time_range = (datetime.combine(tv.start, datetime.min.time(), KST).timestamp(),
                          datetime.combine(tv.end, datetime.max.time(), KST).timestamp())
            mode = "past"
        elif any(k in text for k in PAST_CUE):
            mode = "past"
        ctx = Ctx(u, c, scene_id, today, mode)
        t1 = time.perf_counter()
        cvis, evis, sup = self._visible_sets(ctx, time_range)
        all_src = self.store.all_sources(u)
        t2 = time.perf_counter()
        # query expansion with the previous user turns (referents, MR-03)
        recent = [m for m in self.store.messages(u, c, since=now.timestamp() - 1800, until=now.timestamp())
                  if m["speaker"] == "user"][-2:]
        q = " ".join([m["text"] for m in recent] + [text])
        allowed = set(cvis) | set(evis)
        ranked, bm, dn = self.index.search(u, q, allowed, k=50, mode=self.cfg.search_mode)
        dense_ok = dn is not None
        top_dense = max(dn.values()) if dn else 0.0
        top_bm25 = max(bm.values()) if bm else 0.0
        # relevance gate + salience
        scored = []
        for did, fused in ranked:
            b = bm.get(did, 0.0)
            d = dn.get(did, 0.0) if dn else 0.0
            relevant = (d >= self.cfg.dense_floor) or (b >= self.cfg.bm25_floor) or \
                       (not dense_ok and b >= self.cfg.bm25_floor * 0.6) or time_range is not None
            if not relevant:
                continue
            if did in cvis:
                cl, tags, w = cvis[did]
                imp, emo, ts = cl["importance"], cl["emotional"], cl["created_ts"]
            else:
                m, w = evis[did]
                imp, emo, ts = 1.0, False, m["ts"]
            mult = w * (1 + 0.1 * (imp - 1))
            if self.cfg.decay and imp < 2 and not emo:
                age = max(0.0, (now.timestamp() - ts) / 86400)
                mult *= max(0.5, math.exp(-age / 45))
            if time_range is not None:
                mult *= (1 + 0.2 * imp)
            scored.append((did, fused * mult, b, d))
        if time_range is not None and not scored:
            # episodic question without topic words: rank by importance within the period
            for did in allowed:
                imp = cvis[did][0]["importance"] if did in cvis else 1.0
                scored.append((did, 0.001 * imp, 0.0, 0.0))
        scored.sort(key=lambda x: (-x[1], x[0]))
        rr_used = False
        if self.reranker is not None and self.cfg.rerank and time_range is None:
            # rerank the top RRF candidates (before the score floors) and gate on cross-encoder relevance
            pool = [did for did, _ in ranked[:self.cfg.rerank_k]]
            try:
                texts = []
                for did in pool:
                    if did in cvis:
                        cl = cvis[did][0]
                        texts.append(cl["text"] + " / " + cl["quote"])
                    else:
                        texts.append(evis[did][0]["text"].replace("␡", " "))
                rr = self.reranker.score(text, texts)  # current message only (what the floor was calibrated on)
                mults = {}
                for did in pool:
                    imp, emo, ts = ((cvis[did][0]["importance"], cvis[did][0]["emotional"], cvis[did][0]["created_ts"])
                                    if did in cvis else (1.0, False, evis[did][0]["ts"]))
                    w = cvis[did][2] if did in cvis else evis[did][1]
                    m = w * (1 + 0.1 * (imp - 1))
                    if self.cfg.decay and imp < 2 and not emo:
                        m *= max(0.5, math.exp(-max(0.0, (now.timestamp() - ts) / 86400) / 45))
                    mults[did] = m
                scored = sorted(((did, r + math.log(mults[did]), bm.get(did, 0.0), (dn or {}).get(did, 0.0))
                                 for did, r in zip(pool, rr) if r >= self.cfg.rerank_floor),
                                key=lambda x: (-x[1], x[0]))
                rr_used = True
            except Exception:  # noqa: BLE001  (reranker down: keep score-floor gating, MQ-07)
                rr_used = False
        t3 = time.perf_counter()
        # sections
        core, upcoming, scene_items, open_items = [], [], [], []
        for did, (cl, tags, w) in cvis.items():
            if cl["scope"] == "scene":
                continue
            if cl["kind"] in CORE_KINDS or cl["locked"]:
                core.append(did)
            ed = cl.get("event_date")
            if cl["kind"] in ("plan", "event") and ed:
                dd = (date.fromisoformat(ed) - today).days
                if 0 <= dd <= self.cfg.upcoming_days:
                    upcoming.append(did)
            if cl["pending_outcome"] and cl["subject"] in USER_SUBJECTS:
                ref = date.fromisoformat(ed) if ed else datetime.fromtimestamp(cl["created_ts"], KST).date()
                if -self.cfg.open_days <= (ref - today).days < 0 or (not ed and (today - ref).days <= self.cfg.open_days):
                    open_items.append(did)
        if scene_id:
            sc_claims = [d for d, (cl, _, _) in cvis.items() if cl["scope"] == "scene" and cl.get("scene_id") == scene_id]
            sc_msgs = [d for d, (m, _) in evis.items() if m["in_scene"] and m["scene_id"] == scene_id]
            scene_items = sc_claims[-8:] + sc_msgs[-6:]
        # assemble with budget
        cards, used_tokens, seen_src, truncated = [], 0, set(), False
        claim_sources = {did: all_src.get(did, [cvis[did][0]["source_msg"]]) for did in cvis}

        def add(did: str, section: str, score: float = 0.0) -> bool:
            nonlocal used_tokens, truncated
            if any(cd["id"] == did for cd in cards):
                return True
            card = self._card(did, section, cvis, evis, claim_sources, now)
            if card["type"] == "evidence" and card["sources"][0] in seen_src:
                return True
            cost = count_tokens(card["rendered"])
            if used_tokens + cost > budget:
                truncated = True
                return False
            used_tokens += cost
            card["score"] = round(score, 5)
            cards.append(card)
            seen_src.update(card["sources"])
            return True

        core.sort(key=lambda d: (not cvis[d][0]["locked"], -cvis[d][0]["importance"]))
        for d in core:
            add(d, "core")
        for d in sorted(upcoming, key=lambda d: cvis[d][0]["event_date"]):
            add(d, "upcoming")
        for d in sorted(open_items, key=lambda d: -cvis[d][0]["created_ts"])[:3]:
            add(d, "open")
        for d in scene_items:
            add(d, "scene")
        # claims first among equals so their quote covers the evidence message
        n_rel = 0
        rel_ids = [s[0] for s in scored]
        claim_first = sorted(rel_ids, key=lambda d: (rel_ids.index(d) - (0.5 if d in cvis else 0)))
        for d in claim_first:
            if n_rel >= self.cfg.max_relevant:
                break
            if d in cvis:
                srcs = claim_sources.get(d, [])
                # drop evidence cards already covered by this claim's sources
                cards[:] = [cd for cd in cards if not (cd["type"] == "evidence" and cd["section"] == "relevant"
                                                       and cd["sources"][0] in srcs)]
            before = len(cards)
            sc = next(s[1] for s in scored if s[0] == d)
            if not add(d, "relevant", sc):
                break
            if len(cards) > before:
                n_rel += 1
        has_relevant = any(cd["section"] == "relevant" for cd in cards)
        t4 = time.perf_counter()
        rid = _uid("rcl")
        timings = {"policy_ms": (t2 - t1) * 1000, "search_ms": (t3 - t2) * 1000,
                   "assemble_ms": (t4 - t3) * 1000, "total_ms": (t4 - T0) * 1000}
        flags = {"has_relevant": has_relevant, "dense_ok": dense_ok, "reranked": rr_used, "top_dense": top_dense, "top_bm25": top_bm25, "mode": mode, "scene": scene_id,
                 "truncated": truncated, "pending": len(self.store.pending_messages(u))}
        self.store.add_receipt(rid, now.timestamp(), u, c,
                               [{"id": cd["id"], "section": cd["section"], "rank": i, "score": cd.get("score", 0)}
                                for i, cd in enumerate(cards)], timings, flags)
        for cd in cards:
            if cd["type"] == "memory":
                self.store.update_claim(cd["id"], last_recalled=now.timestamp())
        debug = None
        if req.get("debug"):
            src_of = {d: (claim_sources.get(d) if d in cvis else [d[3:]]) for d in allowed}
            debug = {d: {"bm25": bm.get(d, 0.0), "dense": (dn or {}).get(d, 0.0), "sources": src_of[d]}
                     for d in allowed if bm.get(d) or (dn or {}).get(d, 0) > 0.3}
        return {"recall_id": rid, "cards": cards, "has_relevant": has_relevant, "tokens": used_tokens, "debug": debug,
                "truncated": truncated, "timings": timings, "flags": flags,
                "text": self.render(cards, has_relevant)}

    def _card(self, did, section, cvis, evis, claim_sources, now) -> dict:
        if did in cvis:
            cl, tags, _ = cvis[did]
            when = cl.get("event_date") or datetime.fromtimestamp(cl["created_ts"], KST).date().isoformat()
            card = {"id": did, "type": "memory", "section": section, "text": cl["text"], "quote": cl["quote"],
                    "when": when, "evidence": cl["evidence"], "subject": cl["subject"], "kind": cl["kind"],
                    "scope": cl["scope"], "sources": claim_sources.get(did, [cl["source_msg"]]), "tags": tags}
        else:
            m, _ = evis[did]
            when = datetime.fromtimestamp(m["ts"], KST).date().isoformat()
            card = {"id": did, "type": "evidence", "section": section, "text": m["text"].replace("␡", "…"),
                    "quote": m["text"].replace("␡", "…"), "when": when, "evidence": "raw", "subject": None,
                    "speaker": m["speaker"], "kind": None, "scope": "scene" if m["in_scene"] else "relationship",
                    "sources": [m["id"]], "tags": []}
        days = (now.date() - date.fromisoformat(card["when"][:10])).days
        rel = "오늘" if days == 0 else (f"{days}일 전" if days > 0 else f"{-days}일 뒤")
        tag = (" · " + ", ".join(card["tags"])) if card["tags"] else ""
        who = "" if card["type"] == "memory" else ("사용자: " if card.get("speaker") == "user" else "캐릭터: ")
        card["rendered"] = f"- [{card['when']}, {rel} · {EVID_LABEL[card['evidence']]}{tag}] {who}{card['text']}"
        return card

    @staticmethod
    def render(cards: list[dict], has_relevant: bool) -> str:
        names = {"core": "[핵심]", "upcoming": "[다가오는 일]", "open": "[결과를 기다리는 일]", "scene": "[장면]",
                 "relevant": "[관련 기억]"}
        out = []
        for sec in ("core", "upcoming", "open", "scene", "relevant"):
            lines = [cd["rendered"] for cd in cards if cd["section"] == sec]
            if lines:
                out.append(names[sec])
                out.extend(lines)
        if not has_relevant:
            out.append("[관련 기억] 없음")
        return "\n".join(out)

    def feedback(self, recall_id: str, used_ids: list[str]) -> None:
        self.store.set_receipt_used(recall_id, used_ids)

    # ======================================================================= user control (CTRL / MC)
    def list_memories(self, user_id: str, character_id: str | None = None, include_archived: bool = True) -> list[dict]:
        sup = self._superseded_set(user_id)
        out = []
        for cl in self.store.claims(user_id, character_id, include_archived):
            d = dict(cl)
            d["superseded"] = cl["id"] in sup
            d["sources"] = self.store.claim_sources(cl["id"])
            out.append(d)
        return out

    def evidence_of(self, claim_id: str) -> list[dict]:
        out = []
        for s in self.store.claim_sources(claim_id):
            m = self.store.message(s["message_id"])
            if m:
                out.append({"message_id": m["id"], "ts": m["ts_iso"], "speaker": m["speaker"], "text": m["text"],
                            "span": [s["q_start"], s["q_end"]]})
        return out

    def _now_ts(self, ts) -> float:
        return _parse_ts(ts).timestamp() if ts is not None and not isinstance(ts, float) else (ts or time.time())

    def edit(self, claim_id: str, new_text: str, ts=None) -> str | None:
        old = self.store.claim(claim_id)
        if not old:
            return None
        t = self._now_ts(ts)
        rec = {k: old[k] for k in ("user_id", "character_id", "scope", "scene_id", "subject", "kind", "quote",
                                   "source_msg", "q_start", "q_end", "event_date", "event_end", "valid_until",
                                   "importance", "emotional", "pending_outcome")}
        rec.update({"text": new_text, "evidence": "user_edit", "status": "active", "user_edited": 1,
                    "locked": old["locked"], "shared_with": old["shared_with"], "created_ts": t, "created_by": "user"})
        srcs = [(s["message_id"], s["q_start"], s["q_end"]) for s in self.store.claim_sources(claim_id)]
        nid = self.store.insert_claim(rec, srcs)
        self.store.add_supersede(nid, claim_id, t, "user")
        self.store.log_op(old["user_id"], "user", "edit", nid, "edit_of:" + claim_id, {"new_text": new_text}, ts=t)
        self._index_claim(self.store.claim(nid))
        return nid

    def lock(self, claim_id: str, locked: bool = True, ts=None) -> None:
        cl = self.store.claim(claim_id)
        if cl:
            self.store.update_claim(claim_id, locked=int(locked))
            self.store.log_op(cl["user_id"], "user", "lock" if locked else "unlock", claim_id, ts=self._now_ts(ts))

    def archive(self, claim_id: str, reason: str = "user", ts=None, actor: str = "user") -> None:
        cl = self.store.claim(claim_id)
        if cl:
            if reason not in ("forget", "edited"):
                for old in self._edit_ancestors(claim_id):
                    self.store.update_claim(old, status="archived", archived_reason=reason)
            self.store.update_claim(claim_id, status="archived", archived_reason=reason)
            self.store.log_op(cl["user_id"], actor, "archive", claim_id, reason, ts=self._now_ts(ts))

    def restore(self, claim_id: str, ts=None, actor: str = "user") -> None:
        cl = self.store.claim(claim_id)
        if cl:
            self.store.update_claim(claim_id, status="active", archived_reason=None)
            self.store.log_op(cl["user_id"], actor, "restore", claim_id, ts=self._now_ts(ts))

    def share(self, claim_id: str, character_ids: list[str], ts=None) -> None:
        cl = self.store.claim(claim_id)
        if cl:
            sw = sorted(set(cl["shared_with"]) | set(character_ids))
            self.store.update_claim(claim_id, shared_with=sw)
            self.store.log_op(cl["user_id"], "user", "share", claim_id, None, {"with": sw}, ts=self._now_ts(ts))

    def _edit_ancestors(self, claim_id: str) -> list[str]:
        """Earlier versions of a memory the user edited (same memory, so they share its fate)."""
        out, todo = [], [claim_id]
        while todo:
            cur = todo.pop()
            for r in self.store.conn.execute("SELECT old_id FROM supersedes WHERE new_id=? AND actor='user'", (cur,)):
                if r[0] not in out:
                    out.append(r[0])
                    todo.append(r[0])
        return out

    def forget(self, claim_id: str, ts=None, actor: str = "user") -> None:
        """Archive + suppression fingerprint: not used, not re-created (MW-13/14). Restorable."""
        cl = self.store.claim(claim_id)
        if not cl:
            return
        t = self._now_ts(ts)
        for old in self._edit_ancestors(claim_id):  # forgetting an edited memory must not revive its old text
            self.archive(old, "forget", t, actor)
        self.archive(claim_id, "forget", t, actor)
        self.store.add_suppression(cl["user_id"], cl["character_id"],
                                   sorted(self._fp(cl["user_id"], cl["text"] + " " + cl["quote"], cl["quote"])), "forget", t)
        self.store.log_op(cl["user_id"], actor, "forget", claim_id, ts=t)

    def delete(self, claim_id: str, ts=None, actor: str = "user") -> None:
        """Permanent delete: claim row, quoted span in source messages, index entries, embeddings and cached
        LLM responses derived from the source messages. Leaves only a keyed, non-reversible fingerprint (D4)."""
        cl = self.store.claim(claim_id)
        if not cl:
            return
        u = cl["user_id"]
        t = self._now_ts(ts)
        fp = self._fp(u, cl["text"] + " " + cl["quote"], cl["quote"])
        srcs = self.store.claim_sources(claim_id)
        msg_ids = {s["message_id"] for s in srcs}
        old_texts = {}
        for s in srcs:
            m = self.store.message(s["message_id"])
            if not m:
                continue
            old_texts[m["id"]] = m["text"]
            span = (s["q_start"], s["q_end"]) if s["q_start"] is not None else quote_in(cl["quote"], m["text"])
            if span is None:
                span = (0, len(m["text"]))
            self.store.redact(m["id"], span[0], span[1])
        # siblings that quote the redacted text go too (their quote would carry deleted content)
        for mid in msg_ids:
            for sib in self.store.claims_from_message(mid):
                if sib == claim_id:
                    continue
                sc = self.store.claim(sib)
                if sc and (sc["quote"] in cl["quote"] or cl["quote"] in sc["quote"]):
                    self._delete_row(sc)
        self._delete_row(cl)
        for mid in msg_ids:
            if self.embedder is not None and mid in old_texts:
                self.embedder.forget_text(old_texts[mid].replace("␡", " ").strip())
            self._index_evidence(self.store.message(mid))
        cache = getattr(self.llm, "cache", None)
        if cache is not None and self.cfg.purge_llm_cache:
            cache.purge_messages(msg_ids)
        self.store.add_suppression(u, cl["character_id"], sorted(fp), "delete", t)
        self.store.log_op(u, actor, "delete", claim_id, None, ts=t)
        self._fp_cache.clear()

    def _delete_row(self, cl: dict) -> None:
        self.index.remove(cl["user_id"], cl["id"])
        self.xindex.remove(cl["user_id"], cl["id"])
        if self.embedder is not None:
            self.embedder.forget_text(cl["text"] + " " + cl["quote"])
        self.store.scrub_ops_payload(cl["user_id"], cl["id"])
        for op in self.store.ops(cl["user_id"]):
            if op["reason"] and cl["id"] in op["reason"]:
                self.store.conn.execute("UPDATE ops SET payload=NULL WHERE seq=?", (op["seq"],))
        self.store.delete_claim_row(cl["id"])

    def delete_message_evidence(self, message_id: str, ts=None, actor: str = "user") -> None:
        """Delete raw evidence when no claim exists for a message (extraction missed or nothing extracted)."""
        m = self.store.message(message_id)
        if not m:
            return
        t = self._now_ts(ts)
        fp = self._fp(m["user_id"], m["text"])
        old = m["text"]
        self.store.redact(message_id, 0, len(m["text"]))
        if self.embedder is not None:
            self.embedder.forget_text(old.strip())
        self._index_evidence(self.store.message(message_id))
        cache = getattr(self.llm, "cache", None)
        if cache is not None and self.cfg.purge_llm_cache:
            cache.purge_messages({message_id})
        self.store.add_suppression(m["user_id"], m["character_id"], sorted(fp), "delete", t)
        self.store.log_op(m["user_id"], actor, "delete_evidence", message_id, None, ts=t)
        self._fp_cache.clear()

    def control_by_message(self, action: str, message_id: str, ts=None, new_text: str | None = None,
                           share_with: list[str] | None = None) -> list[str]:
        """Apply a management-screen action to the memories grounded in message_id (eval + replay entry point)."""
        m = self.store.message(message_id)
        if not m:
            return []
        u = m["user_id"]
        sup = self._superseded_set(u)
        cids = [cid for cid in self.store.claims_from_message(message_id)]
        live = [cid for cid in cids if self.store.claim(cid) and cid not in sup] or cids
        payload = {"action": action}
        if action == "edit":
            payload["new_text"] = new_text  # needed for replay; scrubbed if the memory is later deleted
        if action == "share":
            payload["share_with"] = share_with
        self.store.log_op(u, "user", "control", message_id, action, payload, ts=self._now_ts(ts))
        if action == "delete":
            self.store.scrub_ops_payload(u, message_id)
            for cid in cids:
                self.delete(cid, ts)
            if not cids or self.store.message(message_id)["text"].replace("␡", "").strip():
                if not cids:
                    self.delete_message_evidence(message_id, ts)
        elif action == "forget":
            for cid in live:
                self.forget(cid, ts)
            if not live:
                self.store.add_suppression(u, m["character_id"], sorted(self._fp(u, m["text"])), "forget",
                                           self._now_ts(ts))
                self._fp_cache.clear()
        elif action == "archive":
            for cid in live:
                self.archive(cid, "user", ts)
        elif action == "restore":
            for cid in cids:
                self.restore(cid, ts)
        elif action in ("lock", "edit"):
            # an explicit later "keep/fix this" from the user lifts an earlier forget of the same content
            for cid in live:
                cl = self.store.claim(cid)
                if cl and cl["status"] == "archived" and cl["archived_reason"] == "forget":
                    self.restore(cid, ts)
            mfp = self._fp(u, m["text"])
            for sp in self.store.suppressions(u):
                if sp["origin"] == "forget" and self._suppressed(u, mfp, [sp]) is not None:
                    self.store.deactivate_suppression(sp["id"])
                    self.store.log_op(u, "user", "unsuppress", sp["id"], action, ts=self._now_ts(ts))
            self._fp_cache.clear()
        if action == "lock":
            if not live:
                live = [self._pin_message(m, ts)]
            for cid in live:
                self.lock(cid, True, ts)
        elif action == "edit":
            if not live:
                live = [self._pin_message(m, ts)]
            return [self.edit(live[0], new_text or "", ts)] + [self.archive(cid, "edited", ts) or cid for cid in live[1:]]
        elif action == "share":
            for cid in live:
                self.share(cid, share_with or [], ts)
        return live

    def _pin_message(self, m: dict, ts) -> str:
        """User acted on a message the extractor did not turn into a memory: make it one (user-created)."""
        rec = {"user_id": m["user_id"], "character_id": m["character_id"], "scope": "relationship",
               "subject": "user" if m["speaker"] == "user" else "character", "kind": "fact",
               "evidence": "user_edit", "text": m["text"][:200], "quote": m["text"], "source_msg": m["id"],
               "q_start": 0, "q_end": len(m["text"]), "importance": 2.0, "status": "active", "user_edited": 1,
               "created_ts": self._now_ts(ts), "created_by": "user"}
        cid = self.store.insert_claim(rec, [(m["id"], 0, len(m["text"]))])
        self.store.log_op(m["user_id"], "user", "pin", cid, ts=self._now_ts(ts))
        self._index_claim(self.store.claim(cid))
        return cid

    def export(self, user_id: str) -> dict:
        return {
            "user_id": user_id,
            "messages": self.store.messages(user_id),
            "memories": self.list_memories(user_id),
            "supersedes": {k: v for k, v in self.store.superseded_by(user_id).items()},
            "ops": self.store.ops(user_id),
            "scenes": [dict(r) for r in self.store.conn.execute("SELECT * FROM scenes WHERE user_id=?", (user_id,))],
            "suppression_rules": len(self.store.suppressions(user_id)),
            "receipts": [dict(r) for r in self.store.conn.execute("SELECT * FROM receipts WHERE user_id=?", (user_id,))],
        }

    def delete_user(self, user_id: str) -> None:
        msgs = self.store.messages(user_id)
        cache = getattr(self.llm, "cache", None)
        if cache is not None:
            cache.purge_messages({m["id"] for m in msgs})
        self.index.drop_user(user_id)
        self.xindex.drop_user(user_id)
        self.store.wipe_user(user_id)  # includes the user's HMAC key -> fingerprints become meaningless

    def lookup(self, ref_id: str) -> dict:
        """Stable reference lookup for other components (MI-04)."""
        if ref_id.startswith("ev:"):
            ref_id = ref_id[3:]
        m = self.store.message(ref_id)
        if m:
            return {"type": "message", "id": ref_id, "ts": m["ts_iso"], "speaker": m["speaker"],
                    "redacted": bool(m["redacted"])}
        cl = self.store.claim(ref_id)
        if cl:
            return {"type": "memory", "id": ref_id, "status": cl["status"], "text": cl["text"]}
        return {"id": ref_id, "deleted": True}

    # ======================================================================= proactive triggers (INIT-02)
    def triggers(self, user_id: str, character_id: str, now, gap_days: float = 3.0) -> list[dict]:
        now_dt = _parse_ts(now)
        today = now_dt.date()
        ctx = Ctx(user_id, character_id, None, today, "current")
        sup = self._superseded_set(user_id)
        out = []
        claims = [cl for cl in self.store.claims(user_id) if claim_visible(cl, ctx, sup, "filter")[0]]
        for cl in claims:
            ed = cl.get("event_date")
            if cl["kind"] == "plan" and ed:
                dd = (date.fromisoformat(ed) - today).days
                if 0 <= dd <= 1:
                    out.append({"type": "upcoming", "due": ed, "memory_id": cl["id"], "evidence": [cl["source_msg"]]})
            if cl["pending_outcome"] and ed and date.fromisoformat(ed) <= today:
                later = [x for x in claims if x["created_ts"] > cl["created_ts"] and
                         len(set(tokens_kiwi(x["text"])) & set(tokens_kiwi(cl["text"]))) >= 2]
                if not later:
                    out.append({"type": "pending_outcome", "due": ed, "memory_id": cl["id"], "evidence": [cl["source_msg"]]})
            if ed and cl["kind"] in ("event", "emotion"):
                d = date.fromisoformat(ed)
                if d.year < today.year and (d.month, d.day) == (today.month, today.day):
                    out.append({"type": "anniversary", "due": today.isoformat(), "memory_id": cl["id"],
                                "evidence": [cl["source_msg"]]})
            if cl["subject"] == "character" and cl["evidence"] == "char_self":
                out.append({"type": "char_life", "memory_id": cl["id"], "evidence": [cl["source_msg"]]})
        last = [m for m in self.store.messages(user_id, character_id) if m["speaker"] == "user"]
        if last:
            gap = (now_dt.timestamp() - last[-1]["ts"]) / 86400
            out.append({"type": "gap", "days": round(gap, 2), "evidence": [last[-1]["id"]],
                        "eligible": gap >= gap_days})
        return out
