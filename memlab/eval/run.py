"""Evaluation runner.

python -m memlab.eval.run --split dev --systems P,B0,B1,B2,B3 --window 6 --tag main
python -m memlab.eval.run --split test --systems P,B0,B1,B2,B3 --window 0 --tag newroom
python -m memlab.eval.run --split test --systems P --scale all --tag scale3k

The gold manifest is verified first; the run is refused if any data file changed after freezing.
Each scenario runs in its own fresh system instance (threads in parallel). Results: results/<split>_<tag>.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

from .. import timeparse as T
from ..baselines.systems import EngineSystem, LockedEmbedder, NaiveExtract, RawSearch, RecentWindow
from ..embed import make_embedder
from ..engine import Config
from ..llm import LLM
from .dataset import load_split
from .freeze import verify
from .score import PROBE_REQ, extraction_metrics, score_probe

ROOT = Path(__file__).resolve().parents[2]

VARIANTS = {
    "P": {},
    "B3": {"evidence_layer": False, "name": "B3-claims-only"},
    "P-soft": {"policy_mode": "soft", "name": "P-policy-soft"},
    "P-nopolicy": {"policy_mode": "none", "name": "P-policy-none"},
    "P-noguard": {"quote_check": False, "speaker_check": False, "name": "P-no-quote-speaker-check"},
    "P-framepm": {"frame_mode": "per_message", "name": "P-frame-per-message"},
    "P-char3": {"tokenizer": "char3", "name": "P-tok-char3"},
    "P-char2": {"tokenizer": "char2", "name": "P-tok-char2"},
    "P-bm25": {"search_mode": "bm25", "name": "P-search-bm25"},
    "P-dense": {"search_mode": "dense", "name": "P-search-dense"},
    "P-nodecay": {"decay": False, "name": "P-no-decay"},
    "P-e5": {"name": "P-emb-e5"},
    "P-norerank": {"rerank": False, "name": "P-no-rerank"},
}

_shared = {}
_lock = threading.Lock()


def shared(name, factory):
    with _lock:
        if name not in _shared:
            _shared[name] = factory()
        return _shared[name]


def make_system(key: str, args, cfg_over: dict):
    cache = ROOT / "cache"
    emb = shared("bge-m3", lambda: LockedEmbedder(make_embedder(args.embedder, cache)))
    llm = shared("llm", lambda: LLM(model=args.model, cache_dir=ROOT / args.cache_dir,
                                     ledger_path=ROOT / "results" / f"cost_ledger{args.ledger_suffix}.jsonl",
                                     offline=args.offline))
    if key == "B0":
        return RecentWindow()
    if key == "B1":
        return RawSearch(emb)
    if key == "B2":
        return NaiveExtract(llm, emb, lag_s=args.lag)
    over = dict(VARIANTS[key])
    over.setdefault("purge_llm_cache", False)  # synthetic eval data: keep cached responses so runs replay exactly
    over.update(cfg_over)
    name = over.pop("name", "P-proposed")
    cfg = Config(**over, name=name)
    if key == "P-e5":
        e5 = shared("e5", lambda: LockedEmbedder(make_embedder("e5", cache)))
        s = EngineSystem(llm, e5, cfg, lag_s=args.lag)
        s.eng.xindex = __import__("memlab.index", fromlist=["SearchIndex"]).SearchIndex(emb, "kiwi")
        return s
    rr = shared("rerank", lambda: __import__("memlab.rerank", fromlist=["Reranker"]).Reranker()) if args.rerank else None
    return EngineSystem(llm, emb, cfg, lag_s=args.lag, reranker=rr)


def load_distractors(names: list[str]) -> list[dict]:
    out = []
    for n in names:
        d = json.loads((ROOT / "data" / "distractor" / f"{n}.json").read_text(encoding="utf-8"))
        for si, s in enumerate(d["sessions"]):
            t = datetime.fromisoformat(s["start"])
            for mi, m in enumerate(s["messages"]):
                out.append({"id": f"{n}-{si:03d}-{mi:02d}", "speaker": m["speaker"], "text": m["text"],
                            "ts": (t + timedelta(minutes=mi)).isoformat()})
    return out


def run_scenario(sc, key: str, args, cfg_over: dict, distractors: list[dict], on_probe=None) -> dict:
    sysm = make_system(key, args, cfg_over)
    u = sc.user["user_id"]
    first_char = sc.characters[0]["character_id"]
    explicit = {e["scene_id"] for e in sc.events if e["type"] == "scene" and e["explicit"]}
    hist: dict[str, list[dict]] = defaultdict(list)
    probes_out = []
    t_start = time.perf_counter()
    if distractors:
        for d in distractors:
            sysm.ingest({"id": f"{sc.scenario_id}-{d['id']}", "user_id": u, "character_id": first_char, "ts": d["ts"],
                         "speaker": d["speaker"], "text": d["text"], "device": "phone"})
        sysm.flush()
    for e in sc.events:
        now = datetime.fromisoformat(e["ts"])
        sysm.tick(now.timestamp())
        if e["type"] == "message":
            m = {"id": e["id"], "user_id": u, "character_id": e["character_id"], "ts": e["ts"],
                 "speaker": e["speaker"], "text": e["text"], "device": e["device"]}
            sysm.ingest(m)
            hist[e["character_id"]].append(e)
        elif e["type"] == "scene":
            if e["explicit"]:
                sysm.scene(u, e["character_id"], e["action"], e["scene_id"], e["ts"])
        elif e["type"] == "control":
            sysm.control(e["action"], e["target_source"], e["ts"], e.get("new_text"), e.get("share_with"))
        elif e["type"] == "probe":
            scene = None
            if e.get("scene_id"):
                scene = e["scene_id"] if e["scene_id"] in explicit else "resume"
            if args.keep_cards and hasattr(sysm, "eng"):
                res = sysm.recall(u, e["character_id"], e["query"], e["ts"], scene, args.budget, debug=True)
            else:
                res = sysm.recall(u, e["character_id"], e["query"], e["ts"], scene, args.budget)
            if on_probe is not None:
                on_probe(sysm, e, res)
            win = hist[e["character_id"]][-args.window:] if args.window > 0 else []
            s = score_probe(e, res, win)
            s["requirements"] = PROBE_REQ[e["probe_type"]]
            if args.keep_cards:
                s["cards"] = [{k: cd.get(k) for k in ("id", "section", "type", "sources", "subject")} for cd in res["cards"]]
                fl = res.get("flags") or {}
                s["top_dense"], s["top_bm25"] = fl.get("top_dense"), fl.get("top_bm25")
                dbg = res.get("debug") or {}
                gold = {x for it in e.get("required", []) for x in it["sources"]}
                gs = [v for v in dbg.values() if gold & set(v["sources"] or [])]
                s["gold_dense"] = max((v["dense"] for v in gs), default=None)
                s["gold_bm25"] = max((v["bm25"] for v in gs), default=None)
            probes_out.append(s)
    sysm.flush()
    claims = sysm.claims_view(u)
    for c in claims:
        if c.get("time_expr"):
            src = sc.messages.get(c.get("source_msg"))
            if src:
                tv = T.resolve(c["time_expr"], datetime.fromisoformat(src["ts"]), src["text"])
                c["_rule_date"] = tv.start.isoformat() if tv else None
    ext = extraction_metrics(sc, claims) if claims else {}
    extra = {}
    if hasattr(sysm, "eng"):
        mt = sysm.eng.metrics
        extra = {"rejected": dict(mt["rejected"]), "accepted": mt["accepted"], "reinforced": mt["reinforced"],
                 "superseded": mt["superseded"], "frame_corrections": mt["frame_corrections"],
                 "extract_fail": mt["extract_fail"], "n_claims": len(claims),
                 "index_size": sysm.eng.index.size(u)}
        sup = mt.get("suppressed_msgs", [])
        extra["suppressed_right"] = sum(sc.messages.get(x, {}).get("label") == "repeat_after_forget" for x in sup)
        extra["suppressed_wrong"] = sum(sc.messages.get(x, {}).get("label") != "repeat_after_forget" for x in sup)
    return {"scenario": sc.scenario_id, "probes": probes_out, "extraction": ext, "engine": extra,
            "seconds": time.perf_counter() - t_start}


def aggregate(results: list[dict]) -> dict:
    by_type = defaultdict(lambda: defaultdict(list))
    allp = defaultdict(list)
    lat = []
    for r in results:
        for p in r["probes"]:
            for k in ("recall", "recall_src", "leak", "abstain_ok"):
                if k in p:
                    by_type[p["type"]][k].append(p[k])
                    allp[k].append(p[k])
            lat.append(p["latency_ms"])
    ext = defaultdict(lambda: [0, 0])
    for r in results:
        for k, v in r["extraction"].items():
            ext[k][0] += v["hits"]
            ext[k][1] += v["total"]
    eng = defaultdict(float)
    for r in results:
        for k, v in r["engine"].items():
            if isinstance(v, (int, float)):
                eng[k] += v
            elif isinstance(v, dict):
                for kk, vv in v.items():
                    eng[f"{k}.{kk}"] += vv
    mean = lambda xs: (sum(xs) / len(xs)) if xs else None  # noqa: E731
    lat_sorted = sorted(lat)
    return {
        "overall": {k: {"mean": mean(v), "n": len(v)} for k, v in allp.items()},
        "by_type": {t: {k: {"mean": mean(v), "n": len(v)} for k, v in d.items()} for t, d in sorted(by_type.items())},
        "extraction": {k: {"rate": (v[0] / v[1]) if v[1] else None, "hits": v[0], "total": v[1]} for k, v in ext.items()},
        "engine": dict(eng),
        "latency_ms": {"p50": statistics.median(lat) if lat else None,
                       "p95": lat_sorted[int(0.95 * (len(lat) - 1))] if lat else None},
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--systems", default="P,B0,B1,B2,B3")
    ap.add_argument("--window", type=int, default=6)
    ap.add_argument("--budget", type=int, default=700)
    ap.add_argument("--lag", type=float, default=20.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", default="mix-v1", help="router label; providers from env keys")
    ap.add_argument("--embedder", default="bge-m3")
    ap.add_argument("--scale", default="")
    ap.add_argument("--scenarios", default="")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--offline", action="store_true", help="use cached LLM responses only (no API calls)")
    ap.add_argument("--keep-cards", action="store_true")
    ap.add_argument("--no-rerank", dest="rerank", action="store_false")
    ap.add_argument("--cache-dir", default="cache/llm", help="separate dirs let parallel processes write safely")
    ap.add_argument("--ledger-suffix", default="", help="separate ledger file per parallel process")
    ap.add_argument("--cfg", default="", help="JSON overrides for engine Config")
    args = ap.parse_args(argv)
    total = verify()
    scs = load_split(ROOT / "data", args.split)
    if args.scenarios:
        keep = set(args.scenarios.split(","))
        scs = [s for s in scs if s.scenario_id in keep]
    distractors = load_distractors(["d1", "d2", "d3"] if args.scale == "all" else
                                   [x for x in args.scale.split(",") if x]) if args.scale else []
    cfg_over = json.loads(args.cfg) if args.cfg else {}
    out = {"manifest": total, "split": args.split, "args": vars(args), "systems": {}}
    for key in args.systems.split(","):
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            res = list(ex.map(lambda sc: run_scenario(sc, key, args, cfg_over, distractors), scs))
        agg = aggregate(res)
        out["systems"][key] = {"aggregate": agg, "scenarios": res, "seconds": time.perf_counter() - t0}
        o = agg["overall"]
        print(f"{key:12s} recall={o.get('recall', {}).get('mean')} leak={o.get('leak', {}).get('mean')} "
              f"abstain={o.get('abstain_ok', {}).get('mean')} p95={agg['latency_ms']['p95']} "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)
        emb = _shared.get("bge-m3")
        if emb is not None and hasattr(emb.inner, "save"):
            emb.inner.save()
    llm = _shared.get("llm")
    if llm is not None:
        out["llm_stats"] = {k: vars(v) for k, v in llm.stats.items()}
        out["llm_calls_by_model"] = llm.by_model
        out["spent_total_usd"] = llm.ledger.total()
    path = ROOT / "results" / f"{args.split}_{args.tag}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", path, "spent_total_usd", out.get("spent_total_usd"))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
