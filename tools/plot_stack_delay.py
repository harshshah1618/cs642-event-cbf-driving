"""Figure: routes finished vs planner answer delay, with/without extra room (stack rows R2, R8-R17).

  PYTHONPATH=. .venv/bin/python tools/plot_stack_delay.py paper/figures/fig3_delay_reserve.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats import wilson  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] / "runs/final-stack/final"


def rows(key):
    return json.loads((ROOT / f"{key}.json").read_text())


def main():
    out = Path(sys.argv[1])
    series = {True: {0: rows("R2")}, False: {0: rows("R2")}}
    for i, d in enumerate((1, 2, 4, 6, 8)):
        series[True][d] = rows(f"R{8 + 2 * i}")
        series[False][d] = rows(f"R{9 + 2 * i}")
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=220)
    for room, colour, label in ((True, "#2563eb", "6.5 m extra room while waiting"),
                                (False, "#dc2626", "No extra room")):
        xs = sorted(series[room])
        rate, lo, hi = [], [], []
        for d in xs:
            eps = series[room][d]
            k, n = sum(e["success"] for e in eps), len(eps)
            a, b = wilson(k, n)
            rate.append(100 * k / n)
            lo.append(100 * a)
            hi.append(100 * b)
        ax.plot(xs, rate, marker="o", color=colour, label=label, linewidth=2)
        ax.fill_between(xs, lo, hi, color=colour, alpha=0.15, linewidth=0)
    ax.set_xlabel("Time until the planner's lane answer takes effect (s)")
    ax.set_ylabel("Routes finished (%)")
    ax.set_ylim(50, 100)
    ax.set_xticks([0, 1, 2, 4, 6, 8])
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
