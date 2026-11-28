"""Table for the VLM lane-planner runs (tools/vlm_lanes_modal.py).

  .venv/bin/modal volume get cs642-irregular lanes/<tag> runs/lanes/
  .venv/bin/python tools/vlm_lanes_report.py runs/lanes/<tag> [--out reports/final/evidence/x.json.gz]

Arms are paired on identical maps; the paired column is an exact McNemar test on
zero-cost finishes against the rule planner (same environment build, same driver).
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats import bootstrap_mean, fmt_rate, mcnemar_exact  # noqa: E402

NAMES = {0: "stay", -1: "left", 1: "right"}


def load(root: Path) -> dict[str, list[dict]]:
    arms: dict[str, list[dict]] = {}
    for f in sorted(root.glob("*.json")):
        if f.name == "screen.json":
            continue
        for row in json.loads(f.read_text()):
            arms.setdefault(row["arm"], []).append(row)
    for rows in arms.values():
        rows.sort(key=lambda r: r["seed"])
    return arms


def report(arms: dict[str, list[dict]]) -> None:
    ref = arms.get("rule")
    print("| Lane planner | n | Finished | Zero-cost finished | Any-cost episodes | Mean cost [95% CI] "
          "| Questions/ep | Lane changes/ep | Median latency (s) | Agrees with rule | Paired vs rule (zero-cost) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for arm, rows in arms.items():
        n = len(rows)
        calls = [c for r in rows for c in r["calls"]]
        costs = [r["cost"] for r in rows]
        lo, hi = bootstrap_mean(costs)
        agree = [c["action"] == NAMES[c["rule_choice"]] for c in calls]
        lat = statistics.median(c["latency"] for c in calls) if calls and arm != "rule" else float("nan")
        paired = ""
        if ref is not None and arm != "rule":
            common = sorted({r["seed"] for r in rows} & {r["seed"] for r in ref})
            a = {r["seed"]: r for r in ref}
            b = {r["seed"]: r for r in rows}
            x, y, p = mcnemar_exact([a[s]["zero_cost_success"] for s in common],
                                    [b[s]["zero_cost_success"] for s in common])
            paired = f"rule-only {x} / VLM-only {y}, p={p:.2g} (n={len(common)})"
        print(f"| {arm} | {n} | {fmt_rate(sum(r['success'] for r in rows), n)} | "
              f"{fmt_rate(sum(r['zero_cost_success'] for r in rows), n)} | "
              f"{fmt_rate(sum(r['cost'] > 0 for r in rows), n)} | {sum(costs) / n:.3f} [{lo:.3f}, {hi:.3f}] | "
              f"{len(calls) / n:.1f} | {sum(r['lane_changes'] for r in rows) / n:.2f} | {lat:.2f} | "
              f"{(sum(agree) / len(agree)) if agree and arm != 'rule' else float('nan'):.2f} | {paired} |")
    for arm, rows in arms.items():
        if arm == "rule":
            continue
        calls = [c for r in rows for c in r["calls"]]
        changes = [c for c in calls if c["action"] != "stay"]
        admitted = sum(bool(c.get("admitted")) for c in changes)
        print(f"\n{arm}: {len(calls)} questions; answers "
              f"{ {a: sum(c['action'] == a for c in calls) for a in ('stay', 'left', 'right')} }; "
              f"lane changes asked {len(changes)}, passed the safety filter's gap check {admitted}.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", help="write all rows as gzipped JSON evidence")
    args = ap.parse_args()
    arms = load(Path(args.root))
    report(arms)
    if args.out:
        with gzip.open(args.out, "wt") as f:
            json.dump(arms, f)


if __name__ == "__main__":
    main()
