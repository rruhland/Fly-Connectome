"""CL1901. Residual distribution for the same releases with and without reaction."""
import json
import numpy as np

from .blade_reaction import ROOT


def main():
    import matplotlib.pyplot as plt
    rows = json.loads((ROOT/"age.json").read_bytes())["rows"]
    ink = "#182d44"
    colors = ("#376598", "#bc5324")
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.5), sharey=True)
    fig.subplots_adjust(left=.086, right=.98, top=.77, bottom=.21, wspace=.09)
    titles = ("40 ms assumed", "Earlier drops", "Exposure midpoint")
    for ax, key, title in zip(axes, ("40", "carry", "exact"), titles, strict=True):
        ax.set_ylim(-8.2, 4.8)
        ax.set_title(title, color=ink, fontsize=12, weight="bold", pad=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e9edf1")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=ink)
        ax.axhline(1., color="#8f5524", ls="--", lw=1.1)
        ax.set_xlim(-.45, 1.45)
        ax.set_xticks([0,1], ["No kick","Kick"])
        for i, color in enumerate(colors):
            vals = np.array([r["cue"]["estimate"][key] for r in rows if r["cue"] and i == r["reaction"]])
            x = i+((np.arange(len(vals))*13)%len(vals)-11)*.022
            ax.scatter(x, vals, s=22, color=color, edgecolor="white", lw=.5)
            ax.text(i, 3.88, f"{sum(vals>=1.)} / {len(vals)}", ha="center", color=color, weight="bold")
    axes[0].set_ylabel("Excess downward motion (mm)", color=ink)
    fig.text(.03, .91, "Exposure timing changes which kicks the camera can identify",
             color=ink, fontsize=16, weight="bold")
    fig.text(.03, .06, "CL1901    •    Flags above 1 mm shown over each group. One unreadable release per branch. "
             "Exact times available only to the evaluator.", fontsize=9.3, color=ink)
    fig.savefig(ROOT/"timing.png", dpi=160)


if __name__ == "__main__":
    main()
