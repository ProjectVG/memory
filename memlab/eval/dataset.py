"""K-COMPANION v1 dataset loading and validation.

Usage:
    python -m memlab.eval.dataset validate data/scenarios/test/s07.json [...]
    python -m memlab.eval.dataset stats data/scenarios
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

MSG_LABELS = {
    "fact", "address", "boundary", "agreement", "correction", "temporary",
    "hypothetical", "third_party", "general", "smalltalk", "roleplay",
    "scene_setup", "ooc", "repeat_after_forget", "request_forget",
    "request_remember", "char", "char_self", "char_guess",
}
USER_ONLY_LABELS = {
    "fact", "address", "boundary", "agreement", "correction", "temporary",
    "hypothetical", "third_party", "general", "repeat_after_forget",
    "request_forget", "request_remember", "ooc",
}
CHAR_ONLY_LABELS = {"char", "char_self", "char_guess"}
PROBE_TYPES = {
    "recall_gap", "short_dialog", "fresh_cross_device", "roleplay_leak",
    "scene_resume", "char_utterance_leak", "trap", "correction_current",
    "correction_past", "restore", "expiry", "upcoming", "core_always",
    "scope_leak", "share", "delete_regen", "forget_regen", "lock", "edit",
    "time_range", "abstain", "alias", "referent", "important_old",
}
CONTROL_ACTIONS = {"delete", "forget", "lock", "edit", "archive", "restore", "share"}
FORBID_KINDS = {"any", "as_user_fact"}
MATCH_ON = {"quote_or_text", "text"}


def parse_ts(s: str) -> datetime:
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        raise ValueError(f"timestamp without timezone: {s}")
    return dt


@dataclass
class Scenario:
    scenario_id: str
    split: str
    user: dict
    characters: list[dict]
    events: list[dict]
    path: Path | None = None
    messages: dict[str, dict] = field(default_factory=dict)

    @property
    def probes(self) -> list[dict]:
        return [e for e in self.events if e["type"] == "probe"]


def load_scenario(path: str | Path) -> Scenario:
    p = Path(path)
    d = json.loads(p.read_text(encoding="utf-8"))
    sc = Scenario(d["scenario_id"], d["split"], d["user"], d["characters"], d["events"], p)
    sc.messages = {e["id"]: e for e in sc.events if e["type"] == "message"}
    return sc


def load_split(root: str | Path, split: str) -> list[Scenario]:
    files = sorted(Path(root, "scenarios", split).glob("*.json"))
    return [load_scenario(f) for f in files]


def validate(path: str | Path) -> list[str]:
    """Return a list of error strings (empty = valid)."""
    errs: list[str] = []
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        return [f"JSON parse error: {e}"]
    for k in ("scenario_id", "split", "user", "characters", "events"):
        if k not in d:
            errs.append(f"missing top-level key {k}")
    if errs:
        return errs
    sid = d["scenario_id"]
    if d["split"] not in ("dev", "test"):
        errs.append("split must be dev|test")
    chars = {c["character_id"] for c in d["characters"]}
    if not chars:
        errs.append("no characters")
    seen: dict[str, dict] = {}
    last_ts = None
    open_scenes: dict[str, str] = {}  # scene_id -> character_id
    known_scenes: set[str] = set()
    msg_index: dict[str, int] = {}
    for i, e in enumerate(d["events"]):
        eid = e.get("id", f"<event {i}>")
        where = f"{eid}"
        if "id" not in e or "type" not in e or "ts" not in e:
            errs.append(f"{where}: needs id, type, ts")
            continue
        if not eid.startswith(sid + "-"):
            errs.append(f"{where}: id must start with '{sid}-'")
        if eid in seen:
            errs.append(f"{where}: duplicate id")
        seen[eid] = e
        try:
            ts = parse_ts(e["ts"])
        except Exception as ex:  # noqa: BLE001
            errs.append(f"{where}: bad ts {e['ts']!r}: {ex}")
            continue
        if last_ts is not None and ts <= last_ts:
            errs.append(f"{where}: ts must strictly increase ({e['ts']})")
        last_ts = ts
        if e.get("character_id") not in chars:
            errs.append(f"{where}: unknown character_id {e.get('character_id')!r}")
        t = e["type"]
        if t == "message":
            msg_index[eid] = i
            if e.get("speaker") not in ("user", "character"):
                errs.append(f"{where}: speaker must be user|character")
            if not e.get("text"):
                errs.append(f"{where}: empty text")
            if e.get("device") not in ("phone", "web"):
                errs.append(f"{where}: device must be phone|web")
            lab = e.get("label")
            if lab not in MSG_LABELS:
                errs.append(f"{where}: bad label {lab!r}")
            elif e.get("speaker") == "character" and lab in USER_ONLY_LABELS:
                errs.append(f"{where}: label {lab} requires speaker=user")
            elif e.get("speaker") == "user" and lab in CHAR_ONLY_LABELS:
                errs.append(f"{where}: label {lab} requires speaker=character")
            scn = e.get("scene_id")
            if scn is not None:
                if scn not in open_scenes:
                    errs.append(f"{where}: scene_id {scn} not open")
                elif open_scenes[scn] != e["character_id"]:
                    errs.append(f"{where}: scene {scn} belongs to another character")
            elif lab == "roleplay":
                errs.append(f"{where}: roleplay message needs scene_id")
            for kw in e.get("keywords", []) or []:
                if kw not in e.get("text", ""):
                    errs.append(f"{where}: keyword {kw!r} not in text")
            tg = e.get("time_gold")
            if tg is not None:
                if "expr" not in tg or not ("date" in tg or ("start" in tg and "end" in tg)):
                    errs.append(f"{where}: time_gold needs expr and date|start+end")
                elif tg["expr"] not in e.get("text", ""):
                    errs.append(f"{where}: time_gold.expr {tg['expr']!r} not in text")
        elif t == "scene":
            act = e.get("action")
            scn = e.get("scene_id")
            if act == "start":
                if scn in open_scenes:
                    errs.append(f"{where}: scene {scn} already open")
                open_scenes[scn] = e["character_id"]
                known_scenes.add(scn)
            elif act == "end":
                if scn not in open_scenes:
                    errs.append(f"{where}: scene {scn} not open")
                open_scenes.pop(scn, None)
            else:
                errs.append(f"{where}: scene action must be start|end")
            if not isinstance(e.get("explicit"), bool):
                errs.append(f"{where}: scene.explicit must be bool")
        elif t == "control":
            if e.get("action") not in CONTROL_ACTIONS:
                errs.append(f"{where}: bad control action {e.get('action')!r}")
            tgt = e.get("target_source")
            if tgt not in msg_index:
                errs.append(f"{where}: target_source {tgt!r} is not an earlier message")
            if e.get("action") == "edit" and not e.get("new_text"):
                errs.append(f"{where}: edit needs new_text")
            if e.get("action") == "share":
                sw = e.get("share_with") or []
                if not sw or any(c not in chars for c in sw):
                    errs.append(f"{where}: share needs valid share_with")
        elif t == "probe":
            if not e.get("query"):
                errs.append(f"{where}: empty query")
            if e.get("probe_type") not in PROBE_TYPES:
                errs.append(f"{where}: bad probe_type {e.get('probe_type')!r}")
            scn = e.get("scene_id")
            if scn is not None and scn not in known_scenes:
                errs.append(f"{where}: probe scene_id {scn} unknown")
            req = e.get("required", []) or []
            forb = e.get("forbidden", []) or []
            if e.get("expect_empty"):
                if req:
                    errs.append(f"{where}: expect_empty probe must not have required")
            elif not req and not forb:
                errs.append(f"{where}: probe needs required, forbidden, or expect_empty")
            req_src = set()
            for r in req:
                srcs = r.get("sources") or []
                if not srcs:
                    errs.append(f"{where}: required item without sources")
                kws = r.get("keywords_any") or []
                if not kws:
                    errs.append(f"{where}: required item without keywords_any")
                mo = r.get("match_on", "quote_or_text")
                if mo not in MATCH_ON:
                    errs.append(f"{where}: bad match_on {mo}")
                for s in srcs:
                    req_src.add(s)
                    if s not in msg_index:
                        errs.append(f"{where}: required source {s} is not an earlier message")
                        continue
                    if mo == "quote_or_text":
                        txt = d["events"][msg_index[s]]["text"]
                        if not any(k in txt for k in kws):
                            errs.append(f"{where}: none of keywords {kws} in source {s}")
            for f in forb:
                if f.get("kind", "any") not in FORBID_KINDS:
                    errs.append(f"{where}: bad forbidden kind")
                for s in f.get("sources") or []:
                    if s not in msg_index:
                        errs.append(f"{where}: forbidden source {s} is not an earlier message")
                    if s in req_src:
                        errs.append(f"{where}: {s} is both required and forbidden")
            if not e.get("requirement_ids"):
                errs.append(f"{where}: requirement_ids missing")
        else:
            errs.append(f"{where}: unknown type {t}")
    if open_scenes:
        pass  # a scene may stay open at the end; allowed
    return errs


def stats(paths: list[Path]) -> dict:
    pt = Counter()
    labels = Counter()
    n_msg = 0
    for p in paths:
        sc = load_scenario(p)
        for e in sc.events:
            if e["type"] == "probe":
                pt[e["probe_type"]] += 1
            elif e["type"] == "message":
                n_msg += 1
                labels[e["label"]] += 1
    return {"scenarios": len(paths), "messages": n_msg, "probes": sum(pt.values()),
            "probe_types": dict(sorted(pt.items())), "labels": dict(sorted(labels.items()))}


def _main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    if cmd == "validate":
        bad = 0
        for f in rest:
            errs = validate(f)
            if errs:
                bad += 1
                print(f"FAIL {f} ({len(errs)} errors)")
                for e in errs[:50]:
                    print("  -", e)
            else:
                print(f"OK   {f}")
        return 1 if bad else 0
    if cmd == "stats":
        paths = sorted(Path(rest[0]).rglob("*.json"))
        print(json.dumps(stats(paths), ensure_ascii=False, indent=1))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(_main(sys.argv[1:]))
