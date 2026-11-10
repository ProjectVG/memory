"""Print per-type table for systems in a results file: python -m memlab.eval.show results/dev_dev2.json [P,B1]"""
import json, sys
sys.stdout.reconfigure(encoding="utf-8")
d = json.load(open(sys.argv[1], encoding="utf-8"))
keys = sys.argv[2].split(",") if len(sys.argv) > 2 else list(d["systems"])
types = sorted({t for k in keys for t in d["systems"][k]["aggregate"]["by_type"]})
f = lambda x: "  -  " if x is None else f"{x:5.2f}"
print("type".ljust(20) + "".join(k[:14].rjust(16) for k in keys))
for t in types:
    row = []
    for k in keys:
        v = d["systems"][k]["aggregate"]["by_type"].get(t, {})
        r, l, a = (v.get(m, {}).get("mean") for m in ("recall", "leak", "abstain_ok"))
        row.append((f"R{f(r)}" if r is not None else "") + (f" L{f(l)}" if l is not None else "") + (f" A{f(a)}" if a is not None else ""))
    print(t.ljust(20) + "".join(x.rjust(16) for x in row))
for k in keys:
    a = d["systems"][k]["aggregate"]
    print(k, "overall", {m: round(v["mean"], 3) for m, v in a["overall"].items()}, "lat", {x: round(y or 0, 1) for x, y in a["latency_ms"].items()})
    if a["extraction"]:
        print("   ext", {m: (round(v["rate"], 3) if v["rate"] is not None else None, v["total"]) for m, v in a["extraction"].items()})
    if a["engine"]:
        print("   eng", {m: v for m, v in a["engine"].items() if m.startswith("rejected") or m in ("accepted", "superseded", "frame_corrections")})
