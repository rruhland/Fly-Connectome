"""CL1867. Recorded signals and simulated transfer on fixed held-out bodies."""
import argparse
from io import BytesIO
import json
from time import process_time

import numpy as np

from .body_surprise_trials import ROOT


def figure(summary, movement):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    navy, teal, rust = "#223b53", "#007673", "#b74a2d"
    muted, grey = "#4a6377", "#c6d4df"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": navy, "axes.labelcolor": muted,
                         "ytick.color": muted, "xtick.color": muted,
                         "axes.spines.left": False, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.bottom": False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.7, 5.4), dpi=150)
    fig.subplots_adjust(left=.064, right=.977, top=.74, bottom=.24, wspace=.21)
    fig.text(.045, .913, "Memory helped with a steady load and hurt when it reversed",
             fontsize=17, weight="bold")
    fig.text(.045, .85, "Independent comparisons in encoder counts   /   "
             "Eight recorded activations and 24 simulated arm pairs", color=muted, fontsize=10.8)
    left.set_title("Recorded arm  ·  Third shoulder change", loc="left",
                   fontsize=12., pad=15, weight="bold")
    x = np.arange(51, 59)
    real = summary["desk"]["later"]["sign"]
    left.axhline(0., lw=1., color="#8ea6b9")
    left.axhline(.5, ls=":", lw=1.3, color=muted)
    left.plot(x, np.ones(8), "-", label="Observed", lw=2., color=navy)
    left.scatter(x, real["full"]["third"], label="With onset", color=teal, s=44, zorder=4)
    left.scatter(x, real["plain"]["third"], label="Without onset",
                 color=rust, marker="s", s=35, zorder=4)
    left.set_xticks(x)
    left.set_yticks([-1., -.5, 0., .5, 1., 1.5])
    left.set_ylim(-1., 1.55)
    left.set_xlim(50.45, 58.55)
    left.set_xlabel("Desk 65 activation", labelpad=8)
    left.legend(ncols=3, loc="upper center", frameon=False, bbox_to_anchor=(.49, -.23),
                fontsize=9.2, columnspacing=1.1, handletextpad=.45, handlelength=1.7)
    right.set_title("Simulated arms  ·  Mean position error", loc="left",
                    fontsize=12., pad=15, weight="bold")
    sets = [("combined", "second"), ("combined", "switch"),
            ("combined", "restored"), ("reversed", "second")]
    marks = ["Second task", "New arm", "Arm restored", "Load flipped"]
    for k, label, color, z in (("raw", "Raw", grey, -.24), ("reset", "Reset", navy, 0.),
                                ("full", "Memory", teal, .24)):
        y = [movement["stats"][panel][window][k]["full"] for panel, window in sets]
        bars = right.bar(np.arange(4)+z, y, width=.22, color=color, label=label)
        if k == "full":
            right.bar_label(bars, fmt="%.2f", padding=4, fontsize=9.2, color=color)
    right.set_xticks(np.arange(4), marks)
    right.set_yticks(range(5))
    right.set_ylim(0., 4.3)
    right.set_xlabel("Stable hidden load on each arm                  Second task", labelpad=8)
    right.legend(ncols=3, loc="upper center", frameon=False, bbox_to_anchor=(.49, -.23),
                 fontsize=9.2, columnspacing=1.1, handletextpad=.5)
    right.axvline(2.5, ls=":", color=muted, lw=1.1)
    for ax in (left, right):
        ax.tick_params(length=0, pad=5.)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e4ebef", lw=.85)
    buf = BytesIO()
    fig.savefig(buf, format="png", metadata={"Software": "CL1867"})
    plt.close(fig)
    return buf.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    blob = figure(*(json.loads((ROOT/name).read_text()) for name in ("summary.json", "movement.json")))
    p = ROOT/"disturbance.png"
    if parser.parse_args().record:
        with p.open("xb") as f:
            f.write(blob)
    elif p.read_bytes() != blob:
        raise ValueError("Chart changed")
    print("CPU", process_time())
