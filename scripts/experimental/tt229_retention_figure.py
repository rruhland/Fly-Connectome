"""Plot both teaching histories on the same 16 frozen games at two acquired ages."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from . import tt229_matched_curriculum_retention as trial
from .tt4_transfer_trial import _read


def draw():
    results = _read(trial.ROOT / "results.json")
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10.2, 4.8), gridspec_kw={"width_ratios": [1, 1.25]}
    )
    colors = {"short": "#126866", "ordinary": "#9f5523"}
    labels = {"short": "Short points first", "ordinary": "Full points throughout"}
    for name in colors:
        y = [
            results["groups"][name + "_" + stage]["own"]
            for stage in ("before", "after")
        ]
        left.plot(
            [0, 32], y, marker="o", lw=2.6, ms=7, color=colors[name], label=labels[name]
        )
        for x, v in zip([0, 32], y):
            left.annotate(
                str(v),
                (x, v),
                xytext=((-9 if x == 0 else 8), 0),
                textcoords="offset points",
                ha="right" if x == 0 else "left",
                va="center",
                color=colors[name],
                fontweight="bold",
            )
    left.set(
        xlim=(-7, 40),
        ylim=(60, 178),
        xticks=[0, 32],
        xlabel="Additional full practice games",
        ylabel="Total arm returns across 16 held games",
    )
    left.set_title("Frozen evaluation", loc="left", fontweight="bold")
    left.legend(loc="lower left", fontsize=8, frameon=False)
    changes = np.sort(results["release_differences"])
    x = np.arange(1, len(changes) + 1)
    right.axhline(0, color="#5c6067", lw=0.8)
    shades = [
        colors["short"] if n > 0 else colors["ordinary"] if n < 0 else "#666666"
        for n in changes
    ]
    right.vlines(x, 0, changes, colors=shades, linewidth=2)
    right.scatter(x, changes, c=shades, s=29)
    right.set(
        xticks=[1, 4, 8, 12, 16],
        xlabel="Held games, ordered by difference",
        ylabel="Extra returns gained with short practice first",
    )
    right.yaxis.set_major_locator(MaxNLocator(6, integer=True))
    right.set_title("Change on each held game", loc="left", fontweight="bold")
    for ax in (left, right):
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.15)
        ax.set_axisbelow(True)
    fig.suptitle(
        "What happened when both learners moved on to 32 full games?",
        fontsize=15,
        fontweight="bold",
        x=0.07,
        ha="left",
    )
    fig.subplots_adjust(top=0.80, bottom=0.17, left=0.085, right=0.98, wspace=0.48)
    fig.savefig(trial.ROOT / "held-learning.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    draw()
