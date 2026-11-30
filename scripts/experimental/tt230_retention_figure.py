"""Show how the same held matches develop across three successive practice ages."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from . import tt230_sustained_short_origin as course
from .tt4_transfer_trial import _read


def plot():
    d = _read(course.ROOT / "results.json")
    fig, (held, survival) = plt.subplots(1, 2, figsize=(10.6, 4.5))
    age = [0, 32, 96]
    for key, color, label in (
        ("short", "#116762", "Short points first"),
        ("ordinary", "#a05225", "Full points throughout"),
    ):
        scores = [x["own"] for x in d["held"][key]]
        held.plot(age, scores, marker="o", color=color, lw=2.4, label=label)
        other_key = "ordinary" if key == "short" else "short"
        other_scores = [x["own"] for x in d["held"][other_key]]
        for n, v, w in zip(age, scores, other_scores, strict=True):
            held.annotate(
                str(v),
                (n, v),
                textcoords="offset points",
                xytext=(0, 8 if v >= w else -15),
                ha="center",
                fontsize=9,
                color=color,
            )
        rows = _read(course.ROOT / (key + "-final.json.gz"))["rows"]
        values = [r["score"]["learner"] for r in rows]
        thresholds = np.arange(0, max(values) + 2)
        survival.step(
            thresholds,
            [sum(v >= t for v in values) for t in thresholds],
            where="post",
            color=color,
            lw=2.1,
            label=label,
        )
    held.set(
        xticks=age,
        xlim=(-10, 105),
        xlabel="Additional full practice games",
        ylabel="Legal arm returns across the 16 held games",
    )
    held.margins(y=0.28)
    held.set_title("Frozen skill at each training age", loc="left")
    survival.set(
        xlim=(0, None),
        ylim=(0, 16.6),
        yticks=[0, 4, 8, 12, 16],
        xlabel="At least this many consecutive arm returns",
        ylabel="Held games reaching that length",
    )
    survival.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    survival.set_title("Rally length after 96 games", loc="left")
    for ax in (held, survival):
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.15)
    held.legend(loc="best", fontsize=8, frameon=False)
    fig.suptitle(
        "How long does the benefit of short practice last?",
        fontweight="bold",
        fontsize=15,
        x=0.075,
        ha="left",
    )
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.16, top=0.80, wspace=0.35)
    fig.savefig(course.ROOT / "retained-rally-learning.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot()
