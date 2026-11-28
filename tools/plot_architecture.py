"""Figure 1: the driving system (perception -> planner / driver -> safety filter -> car).

  .venv/bin/python tools/plot_architecture.py paper/figures/fig1_architecture.png
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

FAST, SLOW, SENSE, CAR = "#dbeafe", "#fde68a", "#e5e7eb", "#d1fae5"


def box(ax, x, y, w, h, title, lines, colour):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                facecolor=colour, edgecolor="#374151", linewidth=1.1))
    ax.text(x + w / 2, y + h - 0.13, title, ha="center", va="top", fontsize=9.5, weight="bold")
    ax.text(x + w / 2, y + h - 0.42, "\n".join(lines), ha="center", va="top", fontsize=7.4,
            linespacing=1.35)


def arrow(ax, a, b, text=None, dashed=False, offset=(0, 0.08)):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, linewidth=1.2,
                                 color="#374151", linestyle=(0, (4, 3)) if dashed else "-"))
    if text:
        ax.text((a[0] + b[0]) / 2 + offset[0], (a[1] + b[1]) / 2 + offset[1], text, ha="center",
                va="bottom", fontsize=7, style="italic", color="#374151")


def main():
    fig, ax = plt.subplots(figsize=(7.0, 3.3), dpi=220)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    box(ax, 0.1, 1.55, 1.9, 1.5, "Sensors", ["240 LiDAR distances", "speed, heading,", "road edges, bends",
                                              "camera (only when", "the planner asks)"], SENSE)
    box(ax, 2.6, 3.0, 3.0, 1.5, "Planner (slow, when needed)",
        ["Which lane? rule or VLM", "What about this object? VLM",
         "answer takes effect after", "its real thinking time"], SLOW)
    box(ax, 2.6, 0.15, 3.0, 1.45, "Driver (every 0.1 s)",
        ["small PPO network", "steering + throttle", "toward the target lane"], FAST)
    box(ax, 5.95, 1.15, 2.8, 2.0, "Safety filter (every 0.1 s)",
        ["stop 3.2 m behind obstacles", "+6.5 m while waiting", "yield to crossing traffic",
         "road-edge guard", "re-check lane changes"], FAST)
    box(ax, 9.05, 1.6, 0.9, 1.1, "Car", ["steer,", "throttle"], CAR)
    arrow(ax, (2.0, 2.6), (2.6, 3.5))
    arrow(ax, (2.0, 2.0), (2.6, 1.1))
    arrow(ax, (2.0, 2.3), (5.95, 2.3), "LiDAR", offset=(1.2, 0.03))
    arrow(ax, (4.1, 3.0), (4.1, 1.6), "target lane", offset=(-0.5, 0.3))
    arrow(ax, (5.6, 3.55), (6.6, 3.15), "stop / careful,\nextra room", offset=(0.2, 0.1))
    arrow(ax, (5.6, 0.9), (6.5, 1.15), "proposed\ncommand", offset=(0.15, -0.55))
    arrow(ax, (8.75, 2.15), (9.05, 2.15))
    fig.tight_layout(pad=0.2)
    fig.savefig(sys.argv[1])
    print("saved", sys.argv[1])


if __name__ == "__main__":
    main()
