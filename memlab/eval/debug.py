"""DEV ONLY: replay one scenario offline and print failing probes with cards. Refuses test split.
python -m memlab.eval.debug s01 P [probe_type,...]"""
import sys, json
from types import SimpleNamespace
from pathlib import Path
from .dataset import load_scenario
from .run import run_scenario, ROOT

def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sid, key = sys.argv[1], sys.argv[2]
    types = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None
    p = ROOT / "data" / "scenarios" / "dev" / f"{sid}.json"
    if not p.exists():
        raise SystemExit("dev scenarios only")
    sc = load_scenario(p)
    args = SimpleNamespace(lag=20.0, model="gpt-5.4-mini", embedder="bge-m3", offline=True, window=6, budget=700, keep_cards=True)
    r = run_scenario(sc, key, args, {}, [])
    probes = {e["id"]: e for e in sc.probes}
    for s in r["probes"]:
        if types and s["type"] not in types: continue
        bad = s.get("recall", 1) < 1 or s.get("leak", 0) > 0 or s.get("abstain_ok", 1) < 1
        if not bad: continue
        e = probes[s["id"]]
        print("=" * 80); print(s["id"], s["type"], {k: s.get(k) for k in ("recall", "leak", "abstain_ok")}); print("Q:", e["query"])
        for it in e.get("required", []):
            for src in it["sources"]: print("  REQ", src, sc.messages[src]["label"], sc.messages[src].get("scene_id"), sc.messages[src]["text"][:80], it["keywords_any"])
        for it in e.get("forbidden", []):
            for src in it["sources"]: print("  FORB", it.get("kind"), src, sc.messages[src]["label"], sc.messages[src]["text"][:80])
        for cd in s.get("cards", []): print("   card", cd["section"], cd["type"], cd["subject"], cd["sources"][:3])
    print(json.dumps(r["engine"], ensure_ascii=False))
main()
