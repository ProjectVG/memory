"""Build the final-report artifact page from results JSON (numbers are injected, never typed by hand).

python docs/_artifacts/build_report.py  ->  docs/_artifacts/memory-report.html
"""
from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"


def load(name):
    p = R / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def boot(scen_vals, n=1000, seed=0):
    flat = [v for s in scen_vals for v in s]
    if not flat:
        return None
    rnd = random.Random(seed)
    means = []
    for _ in range(n):
        xs = [v for s in (scen_vals[rnd.randrange(len(scen_vals))] for _ in scen_vals) for v in s]
        if xs:
            means.append(sum(xs) / len(xs))
    means.sort()
    return [sum(flat) / len(flat), means[int(0.025 * len(means))], means[int(0.975 * len(means)) - 1]]


def metric(sysres, m, keep=None):
    out = []
    for sc in sysres["scenarios"]:
        if keep and sc["scenario"] not in keep:
            continue
        v = [p[m] for p in sc["probes"] if m in p]
        if v:
            out.append(v)
    return out


def summary(d, keys, keep=None):
    rows = {}
    for k in keys:
        if d and k in d["systems"]:
            s = d["systems"][k]
            rows[k] = {m: boot(metric(s, m, keep)) for m in ("recall", "leak", "abstain_ok")}
    return rows


def by_type(d, keys):
    out = {}
    for k in keys:
        if d and k in d["systems"]:
            out[k] = {t: {m: v[m]["mean"] for m in v if v[m]["mean"] is not None}
                      for t, v in d["systems"][k]["aggregate"]["by_type"].items()}
    return out


def forget_split(d):
    """Per system: did the deleted/forgotten ORIGINAL come back, or only the user's later restatement."""
    import sys
    sys.path.insert(0, str(ROOT))
    from memlab.eval.dataset import load_split
    scs = {s.scenario_id: s for s in load_split(ROOT / "data", "test")}
    out = {}
    for key in ("P", "B3", "B2", "B1", "B0"):
        orig = rep = n = 0
        for sc in d["systems"][key]["scenarios"]:
            s = scs[sc["scenario"]]
            pr = {e["id"]: e for e in s.probes}
            for p in sc["probes"]:
                if p["type"] not in ("delete_regen", "forget_regen") or p.get("cards") is None:
                    continue
                n += 1
                fsrc = {x for f in pr[p["id"]].get("forbidden", []) for x in f["sources"]}
                got = {x for c in p["cards"] for x in c["sources"]} & fsrc
                labs = {s.messages[x]["label"] for x in got}
                orig += any(lb != "repeat_after_forget" for lb in labs)
                rep += "repeat_after_forget" in labs
        out[key] = {"n": n, "original": orig, "restated": rep}
    return out


def main():
    main_d = load("test_final_main.json")
    new_d = load("test_final_newroom.json")
    abl = load("test_final_ablation.json")
    scale = load("test_final_scale3k.json") or load("test_scale3k.json")
    keys = ["P", "B3", "B2", "B1", "B0"]
    keep8 = {"s07", "s10", "s13", "s16", "s19", "s22", "s25", "s28"}
    data = {
        "main": summary(main_d, keys),
        "newroom": summary(new_d, keys),
        "types": by_type(main_d, keys),
        "extraction": {k: {m: v for m, v in main_d["systems"][k]["aggregate"]["extraction"].items()}
                       for k in ("P", "B2")},
        "ablation": summary(abl, list(abl["systems"]) if abl else []),
        "scale": {"normal": summary(main_d, ["P", "B3", "B1"], keep8), "big": summary(scale, ["P", "B3", "B1"])},
        "scale_items": [sc["engine"].get("n_claims") for sc in scale["systems"]["P"]["scenarios"]] if scale else [],
        "latency": json.loads((R / "latency_bench.json").read_text(encoding="utf-8")),
        "timeparse": json.loads((R / "timeparse_test.json").read_text(encoding="utf-8")),
        "forget_split": forget_split(main_d),
        "extraction3": {k: main_d["systems"][k]["aggregate"]["extraction"] for k in ("P", "B3", "B2")},
        "n_types": {t: v["recall"]["n"] if "recall" in v else (v.get("leak") or v.get("abstain_ok"))["n"]
                    for t, v in main_d["systems"]["P"]["aggregate"]["by_type"].items()},
        "manifest": main_d["manifest"][:8],
        "spent": round(main_d.get("spent_total_usd", 0), 2),
    }
    tpl = (Path(__file__).parent / "report_template.html").read_text(encoding="utf-8")
    out = tpl.replace("/*__DATA__*/null", json.dumps(data, ensure_ascii=False))
    (Path(__file__).parent / "memory-report.html").write_text(out, encoding="utf-8")
    print("built", len(out), "bytes")


if __name__ == "__main__":
    main()
