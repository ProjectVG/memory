"""Recall latency vs memory count (MQ-01, MR-02, T-MQ-1 = 150 ms p95). Single thread, no LLM.

python -m memlab.eval.bench --sizes 300,1000,3000,10000 --queries 200

Builds one relationship with N memories (claims) + N/2 raw evidence messages from the distractor corpus
(texts reused cyclically with a numeric suffix to make them distinct), then times recall() end to end
(policy filter + keyword + semantic search + assembly). Embedding of the query is included.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ..embed import make_embedder
from ..engine import Config, MemoryEngine
from ..llm import FakeLLM
from ..store import Store
from .run import ROOT, load_distractors

KST = timezone(timedelta(hours=9))


def build(n: int, emb, texts: list[str]) -> MemoryEngine:
    eng = MemoryEngine(Store(":memory:"), FakeLLM(lambda p, x: {"frames": [], "memories": [], "requests": []}), emb, Config())
    t0 = datetime(2026, 1, 1, 9, 0, tzinfo=KST)
    for i in range(n):
        txt = texts[i % len(texts)] + ("" if i < len(texts) else f" ({i // len(texts)})")
        ts = t0 + timedelta(minutes=10 * i)
        mid = f"b{i}"
        eng.ingest({"id": mid, "user_id": "u", "character_id": "c", "ts": ts.isoformat(), "speaker": "user", "text": txt})
        if i % 3 != 0:  # two thirds become claims, one third stays raw evidence
            cid = eng.store.insert_claim({"user_id": "u", "character_id": "c", "scope": "relationship", "subject": "user",
                                          "kind": "fact", "evidence": "stated", "text": "사용자는 " + txt, "quote": txt,
                                          "source_msg": mid, "q_start": 0, "q_end": len(txt), "importance": 1 + (i % 3),
                                          "status": "active", "created_ts": ts.timestamp(), "created_by": "extractor"},
                                         [(mid, 0, len(txt))])
            eng._index_claim(eng.store.claim(cid))
            eng.store.mark_processed([mid], True)
    return eng


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="300,1000,3000,10000")
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--embedder", default="bge-m3")
    args = ap.parse_args(argv)
    emb = make_embedder(args.embedder, ROOT / "cache")
    texts = [d["text"] for d in load_distractors(["d1", "d2", "d3"]) if d["speaker"] == "user"]
    queries = [t for t in texts[::7]][: args.queries]
    out = {}
    for n in [int(x) for x in args.sizes.split(",")]:
        eng = build(n, emb, texts)
        now = datetime(2026, 1, 1, 9, 0, tzinfo=KST) + timedelta(minutes=10 * n + 60)
        for q in queries[:5]:  # warm-up
            eng.recall({"user_id": "u", "character_id": "c", "text": q, "now": now.isoformat()})
        lat, stage = [], {"policy_ms": [], "search_ms": [], "assemble_ms": []}
        for q in queries:
            t = time.perf_counter()
            r = eng.recall({"user_id": "u", "character_id": "c", "text": q + " 기억나?", "now": now.isoformat()})
            lat.append((time.perf_counter() - t) * 1000)
            for k in stage:
                stage[k].append(r["timings"][k])
        lat.sort()
        out[n] = {"items_indexed": eng.index.size("u"), "p50_ms": statistics.median(lat),
                  "p95_ms": lat[int(0.95 * (len(lat) - 1))],
                  "stage_p50_ms": {k: statistics.median(v) for k, v in stage.items()}}
        print(n, json.dumps(out[n]), flush=True)
        if hasattr(emb, "save"):
            emb.save()
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "latency_bench.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
