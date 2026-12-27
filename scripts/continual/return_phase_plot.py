"""CL1874. Separate the missing contacts from low paddle speeds."""
import gzip
import json

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .return_phase import ROOT


def main():
    data = json.loads(gzip.decompress((ROOT/"results.json.gz").read_bytes()))
    ink, alert, gain, other = "#162f48", "#b3381a", "#007b72", "#6a8097"
    mpl.rcParams.update({"text.color": ink, "axes.labelcolor": ink, "axes.edgecolor": "#c2ced6",
                         "xtick.color": ink, "ytick.color": ink, "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.3))
    fig.subplots_adjust(left=.085, right=.975, top=.74, bottom=.24, wspace=.18)
    fig.text(.045, .918, "Sideways drift warned of missing contacts", weight="bold", size=19)
    fig.text(.045, .855, "At the first camera revision after switching, 14 of 14 missing returns crossed 60 mm. "
                        "Three actual contacts also crossed it.", size=10.5)
    for ax, panel, label in zip(axes, data.values(), ("Development", "Replication"), strict=True):
        b = panel["summary"]["forecasts"]["revision"]["forward"]
        ax.set_title(f"{label}   ·   {b['n']} switches", loc="left", weight="bold", size=12, pad=10)
        ax.set(xlim=(-4, 157), ylim=(-68, 300), xticks=range(0,151,30), yticks=[-44,0,50,100,150,200,250])
        ax.set_yticklabels(["Absent","0","50","100","150","200","250"])
        ax.axvspan(60, 157, color="#fff2db")
        ax.axhspan(-68, -20, color="#eaf0f4")
        ax.axvline(60, lw=1.3, color="#b67a14", linestyle="--")
        ax.axhline(50, lw=.9, color=alert, linestyle=":")
        ax.text(152, 58, "Power cutoff", color=alert, ha="right", size=9)
        ax.text(152, 268, "Warning region", color="#855414", ha="right", size=9)
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.tick_params(length=0)
        ax.grid(axis="y", alpha=.15)
        ax.set_xlabel("Projected lateral distance (mm)", labelpad=7)
        for r in panel["rows"]:
            if r["entry"] is None:
                continue
            x = abs(r["signals"]["revision"]["drift"]["forward"])
            contacts = r["join"]["contacts"]
            y = -44 if len(contacts)<2 else 1000*contacts[1]["speed"]
            color, marker, area, z = {"long": (gain,"D",48,5), "lost": (alert,"X",82,6)}.get(
                r["group"], (other,"o",39,3))
            ax.scatter(x, y, marker=marker, color=color, s=area, linewidth=.65,
                       edgecolors="white", zorder=z)
    axes[0].set_ylabel("Paddle speed at second opportunity (mm/s)", labelpad=9)
    keys = [Line2D([], [], marker=m, color=c, linestyle="", label=l, markersize=7)
            for m,c,l in [("X",alert,"Lost pair"), ("D",gain,"New run through four"), ("o",other,"Other switch")]]
    fig.legend(handles=keys, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5,.078))
    fig.text(.5,.036,"CL1874   /   Simulated drops at 30 Hz. Markers can overlap. A warning does not establish a successful correction.",
             ha="center", color="#51647a", size=9)
    fig.savefig(ROOT/"returns.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
