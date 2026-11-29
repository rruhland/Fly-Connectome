"""Plot the fraction of complete scheduled games reaching each arm-return count."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from . import tt157_retained_corrections as development
from . import tt180_retained_rally_skill as independent
from .tt4_transfer_trial import _read


def series(path):
    return np.array([r["score"]["learner"] for r in _read(path)["rows"]])


def draw():
    decks = (
        (
            "Earlier assessment · 24 launches",
            development.BASE,
            development.ROOT / "ordinary48.json.gz",
        ),
        (
            "Independent assessment · 32 launches",
            independent.ROOT / "before.json.gz",
            independent.ROOT / "after.json.gz",
        ),
    )
    fig, axes = plt.subplots(
        1, 2, figsize=(10.6, 4.3), sharex=True, sharey=True, layout="constrained"
    )
    for ax, (title, before, after) in zip(axes, decks, strict=True):
        for f, label, color in (
            (before, "Before practice", "#586777"),
            (after, "After 48 practice games", "#007363"),
        ):
            v = series(f)
            x = np.arange(0, 56)
            y = np.mean(v[:, None] >= x, axis=0)
            ax.step(x, y, where="post", linewidth=2.1, color=color, label=label)
            for k in (5, 15):
                ax.scatter([k], [y[k]], s=25, color=color, zorder=3)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel("Consecutive legal arm returns")
        ax.set(xlim=(0, 55), ylim=(-0.015, 1.025), xticks=(0, 5, 15, 25, 35, 45, 55))
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_ylabel("Share of games reaching this count")
    axes[1].legend(loc="upper right", frameon=False)
    fig.suptitle(
        "What the SO-101 retained after practice", fontsize=16, fontweight="bold"
    )
    fig.savefig(independent.ROOT / "retained-rally-lengths.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    draw()
