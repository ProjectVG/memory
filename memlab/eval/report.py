"""Build markdown tables from results JSON files.

python -m memlab.eval.report results/test_main.json results/test_newroom.json ... > results/tables.md

Confidence intervals: 95% percentile bootstrap over scenarios (1000 resamples, seed 0) — scenarios, not
probes, are the independent unit (probes inside one synthetic user are correlated).
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict

TARGETS = {"recall": ("≥", 0.80, "T-MEM-1"), "leak": ("≤", 0.02, "T-MEM-3"), "abstain_ok": ("≥", 0.98, "1-T-MEM-3")}
NAMES = {"P": "P 제안", "B0": "B0 최근 대화", "B1": "B1 원문 검색", "B2": "B2 흔한 추출", "B3": "B3 기억만(기존 설계형)"}


def boot(scen_vals: list[list[float]], n=1000, seed=0):
    flat = [v for s in scen_vals for v in s]
    if not flat:
        return None, None, None
    rnd = random.Random(seed)
    means = []
    for _ in range(n):
        pick = [scen_vals[rnd.randrange(len(scen_vals))] for _ in scen_vals]
        xs = [v for s in pick for v in s]
        if xs:
            means.append(sum(xs) / len(xs))
    means.sort()
    return sum(flat) / len(flat), means[int(0.025 * len(means))], means[int(0.975 * len(means)) - 1]


def metric_by_scenario(sysres, metric, types=None):
    out = []
    for sc in sysres["scenarios"]:
        vals = [p[metric] for p in sc["probes"] if metric in p and (types is None or p["type"] in types)]
        if vals:
            out.append(vals)
    return out


def fmt(m, lo, hi, pct=True):
    if m is None:
        return "—"
    f = (lambda x: f"{100 * x:.1f}") if pct else (lambda x: f"{x:.2f}")
    return f"{f(m)} [{f(lo)}–{f(hi)}]"


def main_table(d, keys):
    rows = ["| 시스템 | 회상률 % (정답 근거 포함) | 누설률 % (금지 근거 노출) | 정답 없음 판정 % | 회상 p95 ms |", "|---|---|---|---|---|"]
    for k in keys:
        if k not in d["systems"]:
            continue
        s = d["systems"][k]
        r = boot(metric_by_scenario(s, "recall"))
        l = boot(metric_by_scenario(s, "leak"))
        a = boot(metric_by_scenario(s, "abstain_ok"))
        p95 = s["aggregate"]["latency_ms"]["p95"]
        rows.append(f"| {NAMES.get(k, k)} | {fmt(*r)} | {fmt(*l)} | {fmt(*a)} | {p95:.0f} |")
    return "\n".join(rows)


def type_table(d, keys):
    types = sorted({t for k in keys if k in d["systems"] for t in d["systems"][k]["aggregate"]["by_type"]})
    head = "| 프로브 종류 (n) | " + " | ".join(NAMES.get(k, k) for k in keys if k in d["systems"]) + " |"
    rows = [head, "|---" * (1 + sum(k in d["systems"] for k in keys)) + "|"]
    for t in types:
        cells, n = [], 0
        for k in keys:
            if k not in d["systems"]:
                continue
            v = d["systems"][k]["aggregate"]["by_type"].get(t, {})
            parts = []
            for m, lab in (("recall", "회상"), ("leak", "누설"), ("abstain_ok", "판정")):
                if m in v and v[m]["mean"] is not None:
                    parts.append(f"{lab} {100 * v[m]['mean']:.0f}")
                    n = max(n, v[m]["n"])
            cells.append(" / ".join(parts) or "—")
        rows.append(f"| {t} ({n}) | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def extraction_table(d, keys):
    names = {"fact_captured": "사용자 사실이 기억이 된 비율 (높을수록 좋음)",
             "char_as_user_fact": "캐릭터 말이 사용자 사실이 된 비율 (MEM-05)",
             "trap_as_user_fact": "가정·제3자·일반론이 사용자 사실이 된 비율 (MW-07)",
             "roleplay_as_real": "롤플레이가 현실 기억이 된 비율 (RP-02)",
             "regenerated_after_forget": "잊기·삭제 후 다시 말하면 재생성된 비율 (MW-14)",
             "duplicate_claims": "현재 기억 중 문장 중복 비율 (MW-11)",
             "time_event_date": "상대 시간 → 날짜 정답률: 규칙 우선+LLM 보완 (MW-10)",
             "time_llm_event_date": "상대 시간 → 날짜 정답률: LLM만",
             "time_rule": "상대 시간 → 날짜 정답률: 규칙만"}
    ks = [k for k in keys if k in d["systems"] and d["systems"][k]["aggregate"]["extraction"]]
    rows = ["| 지표 | " + " | ".join(NAMES.get(k, k) for k in ks) + " |", "|---" * (1 + len(ks)) + "|"]
    for m, lab in names.items():
        cells = []
        for k in ks:
            v = d["systems"][k]["aggregate"]["extraction"].get(m)
            cells.append("—" if not v or v["rate"] is None else f"{100 * v['rate']:.1f} ({v['hits']}/{v['total']})")
        rows.append(f"| {lab} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    for path in sys.argv[1:]:
        d = json.load(open(path, encoding="utf-8"))
        keys = list(d["systems"])
        print(f"\n## {path}  (W={d['args']['window']}, budget={d['args']['budget']}, manifest {d['manifest'][:8]})\n")
        print(main_table(d, keys))
        print()
        print(type_table(d, keys))
        print()
        print(extraction_table(d, keys))


if __name__ == "__main__":
    main()
