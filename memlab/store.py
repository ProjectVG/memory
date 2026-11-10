"""SQLite store: the source of truth.

Truth = messages (as received, minus user-requested redactions) + ops log (every change, with actor).
Claims are interpretations derived from messages by the extractor and changed by user operations;
search indexes and embeddings are derived and rebuildable (MQ-05).

Every row carries user_id. Every query in this module filters by user_id, so a store shared by many
users (public server) and a store with one user (local server) behave the same (MQ-09, D10).
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS messages (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  character_id TEXT NOT NULL,
  ts REAL NOT NULL,
  ts_iso TEXT NOT NULL,
  speaker TEXT NOT NULL CHECK (speaker IN ('user','character')),
  text TEXT NOT NULL,
  device TEXT,
  room_id TEXT,
  scene_id TEXT,
  in_scene INTEGER NOT NULL DEFAULT 0,
  frame_source TEXT NOT NULL DEFAULT 'none',
  redacted INTEGER NOT NULL DEFAULT 0,
  processed INTEGER NOT NULL DEFAULT 0,
  attempts INTEGER NOT NULL DEFAULT 0,
  seq INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_msg_rel ON messages(user_id, character_id, ts);
CREATE INDEX IF NOT EXISTS ix_msg_pending ON messages(user_id, processed);

CREATE TABLE IF NOT EXISTS claims (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  character_id TEXT NOT NULL,
  scope TEXT NOT NULL CHECK (scope IN ('relationship','scene','user_global')),
  scene_id TEXT,
  shared_with TEXT NOT NULL DEFAULT '[]',
  subject TEXT NOT NULL,
  kind TEXT NOT NULL,
  evidence TEXT NOT NULL,
  text TEXT NOT NULL,
  quote TEXT NOT NULL,
  source_msg TEXT NOT NULL,
  q_start INTEGER, q_end INTEGER,
  event_date TEXT, event_end TEXT, valid_until TEXT, time_expr TEXT, llm_event_date TEXT,
  importance REAL NOT NULL DEFAULT 1,
  emotional INTEGER NOT NULL DEFAULT 0,
  pending_outcome INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL CHECK (status IN ('active','candidate','archived')),
  archived_reason TEXT,
  locked INTEGER NOT NULL DEFAULT 0,
  user_edited INTEGER NOT NULL DEFAULT 0,
  created_ts REAL NOT NULL,
  created_by TEXT NOT NULL,
  version TEXT,
  reinforced INTEGER NOT NULL DEFAULT 0,
  last_recalled REAL
);
CREATE INDEX IF NOT EXISTS ix_claim_rel ON claims(user_id, character_id);
CREATE INDEX IF NOT EXISTS ix_claim_text ON claims(user_id, character_id, text);
CREATE TABLE IF NOT EXISTS claim_sources (
  claim_id TEXT NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
  message_id TEXT NOT NULL,
  q_start INTEGER, q_end INTEGER,
  PRIMARY KEY (claim_id, message_id)
);
CREATE INDEX IF NOT EXISTS ix_src_msg ON claim_sources(message_id);
CREATE TABLE IF NOT EXISTS supersedes (
  new_id TEXT NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
  old_id TEXT NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
  ts REAL NOT NULL,
  actor TEXT NOT NULL,
  PRIMARY KEY (new_id, old_id)
);
CREATE TABLE IF NOT EXISTS ops (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL NOT NULL,
  user_id TEXT NOT NULL,
  actor TEXT NOT NULL,
  op TEXT NOT NULL,
  target TEXT,
  reason TEXT,
  payload TEXT
);
CREATE INDEX IF NOT EXISTS ix_ops_user ON ops(user_id, seq);
CREATE TABLE IF NOT EXISTS suppression (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  character_id TEXT,
  fp TEXT NOT NULL,
  origin TEXT NOT NULL,
  created_ts REAL NOT NULL,
  active INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS user_keys (
  user_id TEXT PRIMARY KEY,
  key BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS scenes (
  scene_id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  character_id TEXT NOT NULL,
  started_ts REAL NOT NULL,
  ended_ts REAL,
  explicit INTEGER NOT NULL,
  start_msg TEXT
);
CREATE TABLE IF NOT EXISTS frame_state (
  user_id TEXT NOT NULL,
  character_id TEXT NOT NULL,
  scene_id TEXT,
  explicit INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (user_id, character_id)
);
CREATE TABLE IF NOT EXISTS receipts (
  recall_id TEXT PRIMARY KEY,
  ts REAL NOT NULL,
  user_id TEXT NOT NULL,
  character_id TEXT NOT NULL,
  items TEXT NOT NULL,
  used TEXT,
  timings TEXT,
  flags TEXT
);
"""


def _uid(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


class Store:
    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        self.conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        if self.path != ":memory:":
            self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=FULL")
        self.conn.executescript(SCHEMA)
        self._lock = threading.RLock()
        self._seq = (self.conn.execute("SELECT COALESCE(MAX(seq),0) FROM messages").fetchone()[0])

    @contextmanager
    def tx(self):
        with self._lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                yield self.conn
                self.conn.execute("COMMIT")
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise

    # ---------- keys ----------
    def user_key(self, user_id: str) -> bytes:
        row = self.conn.execute("SELECT key FROM user_keys WHERE user_id=?", (user_id,)).fetchone()
        if row:
            return bytes(row["key"])
        k = os.urandom(32)
        self.conn.execute("INSERT OR IGNORE INTO user_keys(user_id, key) VALUES (?,?)", (user_id, k))
        return bytes(self.conn.execute("SELECT key FROM user_keys WHERE user_id=?", (user_id,)).fetchone()["key"])

    # ---------- messages ----------
    def insert_message(self, m: dict) -> bool:
        """Idempotent insert. Returns False if the id already existed (MI-01)."""
        with self.tx() as c:
            if c.execute("SELECT 1 FROM messages WHERE id=?", (m["id"],)).fetchone():
                return False
            self._seq += 1
            c.execute(
                "INSERT INTO messages(id,user_id,character_id,ts,ts_iso,speaker,text,device,room_id,scene_id,in_scene,frame_source,seq)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (m["id"], m["user_id"], m["character_id"], m["ts"], m["ts_iso"], m["speaker"], m["text"],
                 m.get("device"), m.get("room_id"), m.get("scene_id"), int(m.get("in_scene", 0)),
                 m.get("frame_source", "none"), self._seq))
            return True

    def message(self, mid: str) -> dict | None:
        r = self.conn.execute("SELECT * FROM messages WHERE id=?", (mid,)).fetchone()
        return dict(r) if r else None

    def messages(self, user_id: str, character_id: str | None = None, since: float | None = None,
                 until: float | None = None) -> list[dict]:
        q = "SELECT * FROM messages WHERE user_id=?"
        a: list = [user_id]
        if character_id:
            q += " AND character_id=?"
            a.append(character_id)
        if since is not None:
            q += " AND ts>=?"
            a.append(since)
        if until is not None:
            q += " AND ts<=?"
            a.append(until)
        q += " ORDER BY seq"
        return [dict(r) for r in self.conn.execute(q, a)]

    def pending_messages(self, user_id: str | None = None, until_ts: float | None = None) -> list[dict]:
        q = "SELECT * FROM messages WHERE processed=0"
        a: list = []
        if user_id:
            q += " AND user_id=?"
            a.append(user_id)
        if until_ts is not None:
            q += " AND ts<=?"
            a.append(until_ts)
        q += " ORDER BY seq"
        return [dict(r) for r in self.conn.execute(q, a)]

    def set_frame(self, mid: str, in_scene: bool, scene_id: str | None, source: str) -> None:
        self.conn.execute("UPDATE messages SET in_scene=?, scene_id=?, frame_source=? WHERE id=?",
                          (int(in_scene), scene_id, source, mid))

    def mark_processed(self, ids: list[str], ok: bool) -> None:
        with self.tx() as c:
            for i in ids:
                if ok:
                    c.execute("UPDATE messages SET processed=1 WHERE id=?", (i,))
                else:
                    c.execute("UPDATE messages SET attempts=attempts+1 WHERE id=?", (i,))

    def redact(self, mid: str, start: int, end: int) -> None:
        r = self.message(mid)
        if not r:
            return
        t = r["text"]
        new = t[:start] + "␡" + t[end:]
        self.conn.execute("UPDATE messages SET text=?, redacted=redacted+1 WHERE id=?", (new, mid))

    # ---------- claims ----------
    def insert_claim(self, c: dict, sources: list[tuple[str, int | None, int | None]]) -> str:
        # Deterministic id from content: identical inputs give identical ids across runs, so cached
        # extractor responses (whose inputs list existing memory ids) replay exactly.
        if c.get("id"):
            cid = c["id"]
        else:
            raw = f"{c['user_id']}|{c['source_msg']}|{c['text']}|{c['created_by']}|{c['created_ts']}"
            base = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]
            cid, k = f"mem_{base}", 1
            while self.conn.execute("SELECT 1 FROM claims WHERE id=?", (cid,)).fetchone():
                k += 1
                cid = f"mem_{base}_{k}"
        with self.tx() as conn:
            conn.execute(
                "INSERT INTO claims(id,user_id,character_id,scope,scene_id,shared_with,subject,kind,evidence,text,quote,"
                "source_msg,q_start,q_end,event_date,event_end,valid_until,time_expr,llm_event_date,importance,emotional,pending_outcome,"
                "status,locked,user_edited,created_ts,created_by,version) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (cid, c["user_id"], c["character_id"], c["scope"], c.get("scene_id"), json.dumps(c.get("shared_with", [])),
                 c["subject"], c["kind"], c["evidence"], c["text"], c["quote"], c["source_msg"], c.get("q_start"),
                 c.get("q_end"), c.get("event_date"), c.get("event_end"), c.get("valid_until"), c.get("time_expr"),
                 c.get("llm_event_date"), c.get("importance", 1),
                 int(c.get("emotional", 0)), int(c.get("pending_outcome", 0)), c.get("status", "active"),
                 int(c.get("locked", 0)), int(c.get("user_edited", 0)), c["created_ts"], c["created_by"], c.get("version")))
            for (mid, s, e) in sources:
                conn.execute("INSERT OR IGNORE INTO claim_sources(claim_id,message_id,q_start,q_end) VALUES (?,?,?,?)",
                             (cid, mid, s, e))
        return cid

    def claim(self, cid: str) -> dict | None:
        r = self.conn.execute("SELECT * FROM claims WHERE id=?", (cid,)).fetchone()
        return self._claim_row(r) if r else None

    def _claim_row(self, r) -> dict:
        d = dict(r)
        sw = d["shared_with"]
        d["shared_with"] = [] if sw == "[]" else json.loads(sw)
        return d

    def claims(self, user_id: str, character_id: str | None = None, include_archived: bool = True) -> list[dict]:
        q = "SELECT * FROM claims WHERE user_id=?"
        a: list = [user_id]
        if character_id:
            q += " AND character_id=?"
            a.append(character_id)
        if not include_archived:
            q += " AND status!='archived'"
        q += " ORDER BY created_ts, id"
        return [self._claim_row(r) for r in self.conn.execute(q, a)]

    def claim_sources(self, cid: str) -> list[dict]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM claim_sources WHERE claim_id=?", (cid,))]

    def all_sources(self, user_id: str) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for r in self.conn.execute("SELECT s.claim_id, s.message_id FROM claim_sources s JOIN claims c ON c.id=s.claim_id "
                                   "WHERE c.user_id=? ORDER BY s.rowid", (user_id,)):
            out.setdefault(r[0], []).append(r[1])
        return out

    def claims_from_message(self, mid: str) -> list[str]:
        return [r[0] for r in self.conn.execute("SELECT claim_id FROM claim_sources WHERE message_id=?", (mid,))]

    def add_source(self, cid: str, mid: str, s: int | None, e: int | None) -> None:
        self.conn.execute("INSERT OR IGNORE INTO claim_sources(claim_id,message_id,q_start,q_end) VALUES (?,?,?,?)",
                          (cid, mid, s, e))

    def update_claim(self, cid: str, **fields) -> None:
        if "shared_with" in fields:
            fields["shared_with"] = json.dumps(fields["shared_with"])
        sets = ", ".join(f"{k}=?" for k in fields)
        self.conn.execute(f"UPDATE claims SET {sets} WHERE id=?", (*fields.values(), cid))

    def delete_claim_row(self, cid: str) -> None:
        self.conn.execute("DELETE FROM claims WHERE id=?", (cid,))

    def add_supersede(self, new_id: str, old_id: str, ts: float, actor: str) -> None:
        self.conn.execute("INSERT OR IGNORE INTO supersedes(new_id,old_id,ts,actor) VALUES (?,?,?,?)",
                          (new_id, old_id, ts, actor))

    def superseded_by(self, user_id: str) -> dict[str, list[str]]:
        """old_id -> [new_id] for this user's claims."""
        out: dict[str, list[str]] = {}
        for r in self.conn.execute(
                "SELECT s.old_id, s.new_id FROM supersedes s JOIN claims c ON c.id=s.new_id WHERE c.user_id=?",
                (user_id,)):
            out.setdefault(r[0], []).append(r[1])
        return out

    # ---------- ops log (ML-07 / NFR-01) ----------
    def log_op(self, user_id: str, actor: str, op: str, target: str | None, reason: str | None = None,
               payload: dict | None = None, ts: float | None = None) -> None:
        self.conn.execute("INSERT INTO ops(ts,user_id,actor,op,target,reason,payload) VALUES (?,?,?,?,?,?,?)",
                          (ts if ts is not None else time.time(), user_id, actor, op, target, reason,
                           json.dumps(payload, ensure_ascii=False) if payload else None))

    def ops(self, user_id: str, target: str | None = None) -> list[dict]:
        q = "SELECT * FROM ops WHERE user_id=?"
        a: list = [user_id]
        if target:
            q += " AND target=?"
            a.append(target)
        return [dict(r) for r in self.conn.execute(q + " ORDER BY seq", a)]

    def scrub_ops_payload(self, user_id: str, target: str) -> None:
        self.conn.execute("UPDATE ops SET payload=NULL WHERE user_id=? AND target=?", (user_id, target))

    # ---------- suppression ----------
    def add_suppression(self, user_id: str, character_id: str | None, fp: list[str], origin: str, ts: float) -> str:
        sid = _uid("sup")
        self.conn.execute("INSERT INTO suppression(id,user_id,character_id,fp,origin,created_ts) VALUES (?,?,?,?,?,?)",
                          (sid, user_id, character_id, json.dumps(sorted(fp)), origin, ts))
        return sid

    def suppressions(self, user_id: str) -> list[dict]:
        out = []
        for r in self.conn.execute("SELECT * FROM suppression WHERE user_id=? AND active=1", (user_id,)):
            d = dict(r)
            d["fp"] = set(json.loads(d["fp"]))
            out.append(d)
        return out

    def deactivate_suppression(self, sid: str) -> None:
        self.conn.execute("UPDATE suppression SET active=0 WHERE id=?", (sid,))

    # ---------- scenes / frame ----------
    def frame(self, user_id: str, character_id: str) -> dict:
        r = self.conn.execute("SELECT * FROM frame_state WHERE user_id=? AND character_id=?",
                              (user_id, character_id)).fetchone()
        return dict(r) if r else {"user_id": user_id, "character_id": character_id, "scene_id": None, "explicit": 0}

    def set_frame_state(self, user_id: str, character_id: str, scene_id: str | None, explicit: bool) -> None:
        self.conn.execute("INSERT INTO frame_state(user_id,character_id,scene_id,explicit) VALUES (?,?,?,?) "
                          "ON CONFLICT(user_id,character_id) DO UPDATE SET scene_id=excluded.scene_id, explicit=excluded.explicit",
                          (user_id, character_id, scene_id, int(explicit)))

    def add_scene(self, scene_id: str, user_id: str, character_id: str, ts: float, explicit: bool,
                  start_msg: str | None) -> None:
        self.conn.execute("INSERT OR IGNORE INTO scenes(scene_id,user_id,character_id,started_ts,explicit,start_msg) "
                          "VALUES (?,?,?,?,?,?)", (scene_id, user_id, character_id, ts, int(explicit), start_msg))

    def end_scene(self, scene_id: str, ts: float) -> None:
        self.conn.execute("UPDATE scenes SET ended_ts=? WHERE scene_id=?", (ts, scene_id))

    def scenes(self, user_id: str, character_id: str) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM scenes WHERE user_id=? AND character_id=? ORDER BY started_ts", (user_id, character_id))]

    # ---------- receipts (MR-12) ----------
    def add_receipt(self, rid: str, ts: float, user_id: str, character_id: str, items: list, timings: dict,
                    flags: dict) -> None:
        self.conn.execute("INSERT INTO receipts(recall_id,ts,user_id,character_id,items,timings,flags) VALUES (?,?,?,?,?,?,?)",
                          (rid, ts, user_id, character_id, json.dumps(items), json.dumps(timings), json.dumps(flags)))

    def receipt(self, rid: str) -> dict | None:
        r = self.conn.execute("SELECT * FROM receipts WHERE recall_id=?", (rid,)).fetchone()
        if not r:
            return None
        d = dict(r)
        for k in ("items", "used", "timings", "flags"):
            d[k] = json.loads(d[k]) if d[k] else None
        return d

    def set_receipt_used(self, rid: str, used: list[str]) -> None:
        self.conn.execute("UPDATE receipts SET used=? WHERE recall_id=?", (json.dumps(used), rid))

    # ---------- whole-user operations ----------
    def wipe_user(self, user_id: str) -> None:
        with self.tx() as c:
            c.execute("DELETE FROM claims WHERE user_id=?", (user_id,))
            for t in ("messages", "ops", "suppression", "user_keys", "scenes", "frame_state", "receipts"):
                c.execute(f"DELETE FROM {t} WHERE user_id=?", (user_id,))

    def dump_all_text(self) -> str:
        """Concatenate every text column in the DB (for residue scans in tests)."""
        parts = []
        for table in ("messages", "claims", "ops", "receipts", "suppression"):
            for r in self.conn.execute(f"SELECT * FROM {table}"):
                parts.extend(str(v) for v in dict(r).values() if isinstance(v, str))
        return "\n".join(parts)
