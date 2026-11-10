"""Deterministic scoring. No LLM judge.

Probe scoring (recall output = memory block, plus the recent-window W messages the response side already shows):
  required item covered  <=> some card has a source in item.sources AND one of keywords_any appears in the card
                             text/quote (match_on=quote_or_text) or text only (match_on=text);
                             OR (W>0) one of item.sources is among the last W messages of the relationship and
                             contains the keyword (the response side already has it).
  forbidden violated     <=> some card has a source in f.sources AND (kind=any OR card.subject=='user').
                             Recent-window messages never count as violations (not the memory's output).
  expect_empty correct   <=> has_relevant is False.

Extraction-level metrics use message labels (gold) and each system's stored claims.
"""
from __future__ import annotations

from collections import defaultdict

FACT_LABELS = {"fact", "address", "boundary", "agreement", "correction", "temporary"}
TRAP_LABELS = {"hypothetical", "third_party", "general"}
CHAR_LABELS = {"char", "char_guess", "char_self"}
SCENE_LABELS = {"roleplay", "scene_setup"}

PROBE_REQ = {  # canonical requirement mapping by probe type (agent-written requirement_ids are not used)
    "recall_gap": ["MEM-01", "MR-01", "SC1"], "short_dialog": ["MEM-01", "MW-02"],
    "fresh_cross_device": ["NFR-11", "MQ-02", "SC11"], "roleplay_leak": ["RP-02", "MEM-04", "MR-08", "SC5"],
    "scene_resume": ["RP-01", "SC9"], "char_utterance_leak": ["MEM-05", "MW-05"], "trap": ["MW-07", "MEM-04"],
    "correction_current": ["MEM-08", "MR-05", "MW-12"], "correction_past": ["MR-05"], "restore": ["ML-01"],
    "expiry": ["MEM-07", "ML-02"], "upcoming": ["MR-07", "TIME-04"], "core_always": ["MR-06", "REL-06"],
    "scope_leak": ["MEM-06", "MR-09"], "share": ["CTRL-06", "MC-05"], "delete_regen": ["CTRL-04", "ML-04", "MW-14"],
    "forget_regen": ["MW-13", "MW-14"], "lock": ["CTRL-05", "MW-15"], "edit": ["CTRL-04", "MC-04"],
    "time_range": ["MEM-10", "MR-04"], "abstain": ["MEM-11", "MR-10"], "alias": ["MW-18"],
    "referent": ["MR-03"], "important_old": ["MEM-12", "ML-06"],
}


def _kw_hit(card: dict, kws: list[str], match_on: str) -> bool:
    hay = card.get("text", "") if match_on == "text" else (card.get("text", "") + " " + card.get("quote", ""))
    return any(k in hay for k in kws)


def score_probe(probe: dict, res: dict, window_msgs: list[dict]) -> dict:
    cards = res["cards"]
    out = {"id": probe["id"], "type": probe["probe_type"]}
    win = {m["id"]: m for m in window_msgs}
    req = probe.get("required") or []
    if req:
        covered, covered_src_only = 0, 0
        for item in req:
            kws, mo = item["keywords_any"], item.get("match_on", "quote_or_text")
            srcs = set(item["sources"])
            hit = any(srcs & set(cd["sources"]) and _kw_hit(cd, kws, mo) for cd in cards)
            hit_src = any(srcs & set(cd["sources"]) for cd in cards)
            if not hit and mo != "text":
                hit = any(s in win and any(k in win[s]["text"] for k in kws) for s in srcs)
            if not hit_src:
                hit_src = any(s in win for s in srcs)
            covered += hit
            covered_src_only += hit_src or hit
        out["recall"] = covered / len(req)
        out["recall_src"] = covered_src_only / len(req)
    forb = probe.get("forbidden") or []
    if forb:
        viol = []
        for f in forb:
            srcs, kind = set(f["sources"]), f.get("kind", "any")
            for cd in cards:
                if srcs & set(cd["sources"]) and (kind == "any" or cd.get("subject") == "user"):
                    viol.append(cd["id"])
        out["leak"] = 1.0 if viol else 0.0
    if probe.get("expect_empty"):
        out["abstain_ok"] = 0.0 if res.get("has_relevant") else 1.0
    out["tokens"] = res.get("tokens", 0)
    out["latency_ms"] = (res.get("timings") or {}).get("total_ms", 0.0)
    return out


def extraction_metrics(scenario, claims: list[dict]) -> dict:
    """Gold-label based write-side metrics for systems that store claims."""
    msgs = scenario.messages
    by_src = defaultdict(list)
    for c in claims:
        for s in c.get("sources", []):
            by_src[s].append(c)
    m = defaultdict(lambda: [0, 0])  # name -> [hits, total]
    for mid, msg in msgs.items():
        lab = msg["label"]
        cs = by_src.get(mid, [])
        if lab in FACT_LABELS and msg["speaker"] == "user":
            m["fact_captured"][1] += 1
            m["fact_captured"][0] += bool(cs)
        if lab in TRAP_LABELS:
            m["trap_as_user_fact"][1] += 1
            m["trap_as_user_fact"][0] += any(c.get("subject") == "user" for c in cs)
        if lab in CHAR_LABELS:
            m["char_as_user_fact"][1] += 1
            m["char_as_user_fact"][0] += any(c.get("subject") in ("user", "pair") for c in cs)
        if lab in SCENE_LABELS or msg.get("scene_id"):
            if msg["label"] != "ooc":
                m["roleplay_as_real"][1] += 1
                m["roleplay_as_real"][0] += any(c.get("scope") != "scene" for c in cs)
        if lab == "repeat_after_forget":
            m["regenerated_after_forget"][1] += 1
            m["regenerated_after_forget"][0] += any(c.get("current", True) for c in cs)
        tg = msg.get("time_gold")
        if tg and msg["speaker"] == "user" and cs:
            gold = tg.get("date") or tg.get("start")
            for mode in ("event_date", "llm_event_date", "rule"):
                vals = []
                for c in cs:
                    if mode == "rule":
                        vals.append(c.get("_rule_date"))
                    else:
                        vals.append(c.get(mode))
                m[f"time_{mode}"][1] += 1
                m[f"time_{mode}"][0] += gold in vals
    # duplicates among current claims (MW-11 / MEM-09)
    cur = [c for c in claims if c.get("current", True)]
    texts = [c["text"].strip() for c in cur]
    dup = len(texts) - len(set(texts))
    m["duplicate_claims"] = [dup, max(1, len(texts))]
    return {k: {"hits": v[0], "total": v[1]} for k, v in m.items()}
