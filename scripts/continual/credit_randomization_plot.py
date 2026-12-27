"""CL1873. Show how often an online change could affect powered play."""
import gzip
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .credit_randomization import ROOT


def draw():
    x = json.loads(gzip.decompress((ROOT/"results.json.gz").read_bytes()))
    fig = plt.figure(figsize=(11, 6.1), facecolor="#fbfaf6")
    ink, grey = "#152d43", "#61717f"
    teal, red = "#067963", "#ad4031"
    fig.text(.045, .931, "Which drops could online feedback change?", fontsize=20,
             fontweight="bold", color=ink)
    fig.text(.045, .875, "Only drops with unequal powered outcomes are shown. Each mark compares"
             " joining the cyclic response with landing.", fontsize=11, color=grey)
    sets = [(x, "48 earlier offers"), (x["validation"], "24 new offers")]
    for col, (study, name) in enumerate(sets):
        left = .055 + col*.49
        ax = fig.add_axes([left, .30, .408, .414], facecolor="#fbfaf6")
        cases = [d for d in study["ready"]["decisions"] if d["difference"]]
        full = {d["seed"]: d for d in study["full"]["decisions"]}
        ax.set_title(name, loc="left", fontsize=13, pad=17, color=ink, weight="bold")
        ax.axhline(0, color=grey, lw=.95)
        for i, d in enumerate(cases):
            v = d["difference"]
            color = (teal if v > 0 else red) if d["past"] else "#9aa5ae"
            ax.plot([i, i], [0, v], color=color, lw=2)
            ax.scatter(i, v, s=85, c=color, edgecolors="white", zorder=3)
            for label, study_case in (("Ready", d), ("Full", full[d["seed"]])):
                if study_case["frozen"] != study_case["online"]:
                    ax.scatter(i, v, s=182, facecolors="none", edgecolors=ink, lw=1.1, zorder=4)
                    ax.text(i, v-.38, label, color=ink, ha="center", va="top", size=10)
        ax.set_xticks(np.arange(len(cases)), [d["seed"] for d in cases],
                      rotation=48, ha="right", fontsize=9)
        ax.set_ylim(-2.85, 3.5)
        ax.set_xlim(-.7, len(cases)-.3)
        ax.set_yticks(range(-2, 4), ["−2", "−1", "0", "+1", "+2", "+3"])
        ax.tick_params(length=0, colors=grey)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", linewidth=.55, color="#dce0e1")
        ax.set_axisbelow(True)
    icons = [Line2D([], [], color=c, marker="o", markersize=7, lw=0, label=l)
             for c, l in [("#9aa5ae", "No earlier eligible lesson"), (teal, "Join better with a prior lesson"),
                          (red, "Landing better with a prior lesson")]]
    fig.legend(handles=icons, frameon=False, loc="center", bbox_to_anchor=(.5, .811),
               ncol=3, labelcolor=ink, fontsize=10.5)
    fig.text(.045, .124, "Rings mark changes from frozen. On the new offers, Full switched to join"
             " on 187207 (−1). Ready switched to landing", color=ink, fontsize=11)
    fig.text(.045, .077, "on 187212 (+2). A fixed reward of two produced the same Ready gain."
             " Neither learner changed a score on the earlier offers.", color=ink, fontsize=11)
    fig.savefig(ROOT/"decisions.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    draw()
