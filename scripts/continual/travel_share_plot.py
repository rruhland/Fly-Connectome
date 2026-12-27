"""CL1906. Plot the trade between the two powered rises on responsive cameras."""
import gzip
import json
from time import process_time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from .travel_share_score import ROOT, RESULT


def main():
    reference = json.loads(gzip.decompress(RESULT.read_bytes()))["rows"]
    comparison = json.loads(gzip.decompress((ROOT/"responsive.json.gz").read_bytes()))["rows"][:10]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.25), sharey=True)
    fig.subplots_adjust(left=.078, right=.97, bottom=.215, top=.785, wspace=.08)
    fig.text(.03, .92, "Saving elbow and wrist travel reduced every first rise", fontsize=17, weight="bold")
    fig.text(.03, .852, "Five selected pairs with responsive cameras.  Open circles show the original, filled circles the new movement.", fontsize=11)
    colors = ("#1967a3", "#ac453b", "#7757b6", "#2c865d", "#65564e")
    for j, ax in enumerate(axes):
        ax.set_xlim(36, 100)
        ax.set_ylim(15, 61)
        ax.add_patch(Rectangle((45, 45), 55, 16, color="#e5f4ec"))
        ax.text(47, 57, "Both ≥45 mm", color="#19634f", fontsize=10)
        ax.set_title(("Constant rebound", "Speed-dependent damping")[j], fontsize=12, weight="bold")
        ax.axhline(45, linestyle="--", lw=1, color="#78858c")
        ax.axvline(45, linestyle="--", lw=1, color="#78858c")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Rise after first lift (mm)")
        for color, row in zip(colors, comparison[j::2], strict=True):
            old = reference[2*row["i"]+j]
            assert row["seed"] == old["seed"] and row["law"] == old["law"]
            a, b = [tuple(v[1]*1000 for v in h[1:3]) for h in (old["carry"]["base"]["hits"], row["hits"])]
            assert all(v[0]>.05 for v in row["hits"][1:3]+old["carry"]["base"]["hits"][1:3])
            ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color=color, lw=1.8,
                                                             shrinkA=3, shrinkB=4))
            ax.scatter(*a, s=42, color="white", edgecolors=color, linewidth=1.6, zorder=3)
            ax.scatter(*b, s=42, color=color, zorder=3)
            if not j:
                fig.text(.07+colors.index(color)*.124, .05, str(row["seed"]), color=color, fontsize=11, weight="bold")
    axes[0].set_ylabel("Rise after second lift (mm)")
    fig.text(.674, .05, "All shown blade speeds exceeded 50 mm/s.", fontsize=10)
    fig.savefig(ROOT/"rises.png", dpi=150)
    print("CPU", process_time())


if __name__ == "__main__":
    main()
