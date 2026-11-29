"""Compare retained rally lengths at two independently assigned stages of training."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

from . import tt189_short_exposure as early
from . import tt207_reuse_retention as later
from .tt4_transfer_trial import _read


def draw():
    _, initial, full = early.VERIFIERS[294]
    courses = [
        (
            "294 practice receives",
            "32 evaluation games",
            [
                ("Starting bank", initial, "#687784"),
                ("Practice capped at 3", early.ROOT / "exam-294.json.gz", "#986129"),
                ("Full-game practice", full, "#006d69"),
            ],
        ),
        (
            "24 further training games",
            "24 new-draw evaluation games",
            [
                ("Ordinary learning", later.ROOT / "ordinary.json.gz", "#687784"),
                ("Learning when to reuse", later.ROOT / "reuse.json.gz", "#006d69"),
            ],
        ),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.9), layout="constrained")
    thresholds = np.array([1, 5, 15, 30])
    x = np.arange(len(thresholds))
    for ax, (stage, exam, methods) in zip(axes, courses, strict=True):
        assignments = None
        width = 0.74 / len(methods)
        for i, (label, source, color) in enumerate(methods):
            d = _read(Path(source))
            if assignments is not None and assignments != d["cards"]:
                raise ValueError("Plot requires matched complete games within a panel")
            assignments = d["cards"]
            if len(d["rows"]) != len(assignments):
                raise ValueError("Incomplete exam")
            scores = np.asarray([r["score"]["learner"] for r in d["rows"]])
            counts = np.sum(scores[:, None] >= thresholds, axis=0)
            bars = ax.bar(
                x + (i - (len(methods) - 1) / 2) * width,
                counts,
                width=width * 0.90,
                color=color,
                label=label,
            )
            ax.bar_label(bars, padding=2, fontsize=9)
        ax.set_title(f"{stage}\n{exam}", fontsize=12, loc="left", pad=9)
        ax.set(
            xticks=x,
            xticklabels=thresholds,
            xlabel="Minimum consecutive arm returns",
            ylim=(0, len(assignments) + 2),
        )
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.18)
        ax.yaxis.set_major_locator(MultipleLocator(5))
        ax.legend(loc="upper right", frameon=False, fontsize=9)
    axes[0].set_ylabel("Games reaching that length")
    fig.suptitle(
        "How often did practice produce a longer rally?", fontsize=16, fontweight="bold"
    )
    fig.savefig(later.ROOT / "retained-rally-thresholds.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    draw()
