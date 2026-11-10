"""TIME-02 / MW-10: rule parser accuracy on the frozen relative-time set. python -m memlab.eval.timeeval test"""
import json, sys
from collections import Counter
from datetime import datetime
from .freeze import verify, ROOT
from ..timeparse import resolve

def main():
    sys.stdout.reconfigure(encoding="utf-8")
    verify()
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    ok = n = unparsed = 0
    by = Counter(); byok = Counter()
    for line in (ROOT / "timeparse" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
        d = json.loads(line); n += 1
        tv = resolve(d["expr"], datetime.fromisoformat(d["ref"]), d["text"])
        gold = (d["date"], d["date"]) if d.get("date") else (d["start"], d["end"])
        got = (tv.start.isoformat(), tv.end.isoformat()) if tv else None
        unparsed += tv is None
        by[d["kind"]] += 1
        if got == gold:
            ok += 1; byok[d["kind"]] += 1
    res = {"split": split, "n": n, "accuracy": ok / n, "unparsed": unparsed,
           "by_kind": {k: f"{byok[k]}/{by[k]}" for k in by}}
    print(json.dumps(res, ensure_ascii=False))
    (ROOT.parent / "results" / f"timeparse_{split}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

main()
