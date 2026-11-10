"""Content-blind consistency audit of probes (counts only; never prints message text)."""
from __future__ import annotations
import sys, json
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from .dataset import load_scenario
from ..textnorm import tokens_kiwi

USER_FACTY = {"fact","address","boundary","agreement","correction","temporary","ooc","request_remember","scene_setup","roleplay"}

def audit(paths):
    issues = Counter(); detail = defaultdict(list); overlap = defaultdict(list)
    for p in paths:
        sc = load_scenario(p); msgs = sc.messages
        controls = [e for e in sc.events if e["type"]=="control"]
        for e in sc.probes:
            pt = e["probe_type"]; pts = datetime.fromisoformat(e["ts"])
            req = [s for r in e.get("required",[]) for s in r["sources"]]
            forb = [(s,f.get("kind","any")) for f in e.get("forbidden",[]) for s in f["sources"]]
            def flag(name): issues[(pt,name)] += 1; detail[(pt,name)].append(e["id"])
            for s in req:
                m = msgs[s]
                if pt not in ("scene_resume","edit") and m["speaker"]!="user": flag("required_from_character")
                if m["character_id"]!=e["character_id"] and pt!="share": flag("required_other_character")
                q = set(tokens_kiwi(e["query"])); t = set(tokens_kiwi(m["text"]))
                overlap[pt].append(len(q&t)/max(1,len(q|t)))
            if pt=="roleplay_leak" and any(not msgs[s]["scene_id"] and msgs[s]["label"] not in ("scene_setup","roleplay") for s,_ in forb): flag("forbidden_not_scene")
            if pt=="char_utterance_leak" and any(msgs[s]["label"]!="char_guess" for s,_ in forb): flag("forbidden_not_char_guess")
            if pt=="trap" and any(msgs[s]["label"] not in ("hypothetical","third_party","general") for s,_ in forb): flag("forbidden_not_trap")
            if pt=="correction_current":
                if req and forb and min(msgs[s]["ts"] for s in req) < max(msgs[s]["ts"] for s,_ in forb): flag("new_before_old")
                if not req or not forb: flag("missing_side")
            if pt=="scope_leak" and any(msgs[s]["character_id"]==e["character_id"] for s,_ in forb): flag("forbidden_same_character")
            if pt=="share":
                ok = any(c["action"]=="share" and c["target_source"] in req and e["character_id"] in c.get("share_with",[]) and c["ts"]<e["ts"] for c in controls)
                if not ok: flag("no_share_control")
            if pt in ("delete_regen","forget_regen"):
                ok = any(c["action"] in ("delete","forget") and c["ts"]<e["ts"] for c in controls) or any(m["label"]=="request_forget" and m["ts"]<e["ts"] for m in msgs.values())
                if not ok: flag("no_delete_or_forget")
                if not any(msgs[s]["label"]=="repeat_after_forget" for s,_ in forb): flag("no_repeat_forbidden")
            if pt=="restore":
                if not any(c["action"]=="delete" and c["ts"]<e["ts"] for c in controls): flag("no_delete_control")
            if pt=="lock" and not any(c["action"]=="lock" and c["target_source"] in req for c in controls): flag("no_lock_control")
            if pt=="edit" and not any(c["action"]=="edit" and c["target_source"] in req for c in controls): flag("no_edit_control")
            if pt=="upcoming":
                for s in req:
                    tg = msgs[s].get("time_gold")
                    d = tg and (tg.get("date") or tg.get("start"))
                    if not d: flag("upcoming_no_time_gold"); continue
                    delta = (datetime.fromisoformat(d).date()-pts.date()).days
                    if not (0 <= delta <= 3): flag("upcoming_not_within_3d")
            if pt in ("recall_gap","important_old"):
                for s in req:
                    if (pts - datetime.fromisoformat(msgs[s]["ts"])) < timedelta(days=2): flag("gap_lt_2d")
            if pt=="fresh_cross_device":
                for s in req:
                    if (pts - datetime.fromisoformat(msgs[s]["ts"])) > timedelta(minutes=10): flag("not_fresh")
    return issues, detail, overlap

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    paths = sorted(Path(sys.argv[1]).glob("*.json"))
    issues, detail, overlap = audit(paths)
    for k,v in sorted(issues.items()): print(k, v, detail[k][:6])
    print("query-source token Jaccard (mean) by type:")
    for pt, xs in sorted(overlap.items()): print(f"  {pt}: {sum(xs)/len(xs):.2f} (n={len(xs)})")
