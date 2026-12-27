"""CL1857. Plot scored pairs without recomputing or selecting any action."""
from time import process_time

START = process_time()

import gzip
import json
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

ROOT = Path("artifacts/cl1857_travel_rebound")
INK, MUTED, LINE = "#142e45", "#475f75", "#dbe4ec"
STYLES = {0: ("o", "#68859f"), 1: ("^", "#007767"), -1: ("v", "#be4c19")}


def pairs(results):
    for panel in results["panels"].values():
        for row in panel["rows"]:
            if row["first"] is None:
                continue
            a, b = row["ordinary"], row["carry"]
            yield (row["seed"], b["peak"]-a["peak"], b["image"]-a["image"], a["n"], b["n"])


def plot(data):
    rows = list(pairs(data))
    stats = data["total"]
    scores = sorted((r for r in rows if r[3] != r[4]), key=lambda r: r[1])
    assert len(rows) == stats["observed"]["n"] == stats["observed"]["correct"] == 22
    assert all(x*y > 0 for _, x, y, _, _ in rows)
    assert sum(x < 0 for _, x, *_ in rows) == 21
    assert sum(x < -5 for _, x, *_ in rows) == stats["large"]["n"] == 6
    assert len(scores) == 4 and all(r[1] < 0 for r in scores)
    assert sum(b-a for _, _, _, a, b in scores) == 1
    assert sum(len(p["rows"]) for p in data["panels"].values()) == 72

    fig = Figure(figsize=(12.0, 6.65), dpi=150, facecolor="white")
    FigureCanvasAgg(fig)

    def label(x, y, text, size=11, color=INK, weight="normal", align="left"):
        fig.text(x, y, text, fontsize=size, color=color, fontweight=weight,
                 va="center", ha=align)

    def rule(y):
        fig.add_artist(Line2D([.525, .96], [y, y], transform=fig.transFigure,
                              color=LINE, linewidth=1))

    label(.043, .934, "A smaller gap accompanied both gains and losses", 20, weight="bold")
    label(.043, .866, "CL1857    /    Each point shows carry minus ordinary on the same simulated release. "
          "Negative values mean less clearance.", 11, MUTED)
    ax = fig.add_axes([.095, .15, .365, .64])
    ax.set(xlim=(-8.25, 1.25), ylim=(-9.8, 1.25), xticks=[-8, -6, -4, -2, 0],
           yticks=[-8, -6, -4, -2, 0])
    ax.set_axisbelow(True)
    ax.grid(color="#e6edf3")
    ax.axvline(0, color="#9eb1c2", lw=1)
    ax.axhline(0, color="#9eb1c2", lw=1)
    ax.plot([-9, 2], [-9, 2], color=MUTED, linestyle=(0, (4, 4)), linewidth=1.2)
    ax.tick_params(colors=MUTED, length=0, pad=8)
    ax.set_xlabel("Physical change in peak clearance (mm)", labelpad=10, color=INK)
    ax.set_ylabel("Camera estimate of the change (mm)", labelpad=10, color=INK)
    for edge in ax.spines.values():
        edge.set_visible(False)
    for seed, x, y, before, after in rows:
        direction = (after > before)-(after < before)
        marker, color = STYLES[direction]
        ax.scatter([x], [y], marker=marker, color=color, edgecolors="white",
                   linewidth=.95, s=135 if direction else 58, zorder=4 if direction else 3)
        if direction:
            left = seed == 182003
            ax.annotate(str(seed), (x, y), xytext=(-9 if left else 9, -2), textcoords="offset points",
                        ha="right" if left else "left",
                        fontsize=9, color=color, fontweight="bold", va="center", zorder=5)
    ax.text(.033, .975, "Dashed line = exact agreement\nGray points = same lift count", color=MUTED, fontsize=9,
            transform=ax.transAxes, va="top")

    label(.525, .779, "Clearance fell on 21 of 22 changed releases", 12.6, weight="bold")
    label(.525, .724, "The camera got all 22 signs right. Always predicting", 11, MUTED)
    label(.525, .679, "a decrease got 21 right, including all six over 5 mm.", 11, MUTED)
    label(.525, .634, f'Mean absolute error was {stats["observed"]["mae"]:.2f} mm, compared with', 11, MUTED)
    label(.525, .589, f'{stats["observed"]["zero"]:.2f} mm for predicting no change.', 11, MUTED)

    label(.525, .527, "Only four scores changed, all with less clearance", 12, weight="bold")
    for x, word, align in [(.55, "Release", "left"), (.728, "Physical", "right"),
                           (.832, "Camera", "right"), (.956, "Lifts", "right")]:
        label(x, .477, word, 10, MUTED, "bold", align)
    rule(.457)
    for i, (seed, x, y, before, after) in enumerate(scores):
        v = .415-i*.08
        marker, color = STYLES[1 if after > before else -1]
        fig.add_artist(Line2D([.532], [v], marker=marker, markersize=8, color=color,
                              linestyle="", transform=fig.transFigure))
        label(.55, v, str(seed), 11, color, "bold")
        for col, value in ((.728, x), (.832, y)):
            label(col, v, f"{value:+.2f} mm".replace("-", "−"), align="right")
        label(.956, v, f"{before}  →  {after}", 11, color, "bold", "right")
        rule(v-.04)
    label(.525, .086, f'Over 72 releases, gaining {stats["carry"]["gain"]} lifts and losing {stats["carry"]["loss"]}'
          f' brought the total', 11, INK)
    label(.525, .044, f'from {stats["ordinary"]["n"]} to {stats["carry"]["n"]}.', 11, INK)
    return fig


def main():
    results = json.loads(gzip.decompress((ROOT/"results.json.gz").read_bytes()))
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 11}):
        plot(results).savefig(ROOT/"clearance.png")
    print(f"CPU {process_time()-START:.3f} s")


if __name__ == "__main__":
    main()
