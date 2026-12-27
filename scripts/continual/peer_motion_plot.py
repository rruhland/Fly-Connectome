"""Plot two published Desk 65 trajectories and the matched recorded-clock replay."""
from hashlib import sha256
import json
from time import process_time

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from . import hold_forecast, response_shape
from .peer_motion_score import ROOT, SHAPE, STEP


def draw():
    mpl.rcParams.update({"font.size": 11, "svg.fonttype": "none", "svg.hashsalt": "cl1657",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "text.color": "#142d41", "axes.labelcolor": "#142d41",
                         "xtick.color": "#345365", "ytick.color": "#345365"})
    raw = hold_forecast.recorded()
    model = json.loads(SHAPE.read_bytes())
    assert sha256(raw.encode()).hexdigest() == model["digest"]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.8), sharey=True)
    fig.subplots_adjust(left=.09, right=.976, top=.725, bottom=.2, wspace=.085)
    fig.text(.045, .928, "The shoulder reversed after a one-count adjustment",
             fontsize=17, weight="bold")
    fig.text(.045, .86, "In both recorded attempts the shoulder returned three counts over the next two reads.",
             fontsize=12)
    for key, u, q, t, a in response_shape.records(raw):
        if key not in ("51", "52"):
            continue
        ax = axes[int(key)-51]
        response = response_shape.predict(response_shape.basis(u, t, a), np.array(model["fits"]["elbow"]))
        y = np.rint(q[:, 0]/STEP)
        command = np.rint(u[:, 0]/STEP)
        simulated = np.rint(response[:, 0]/STEP)
        ax.set_ylim(-25, 4)
        ax.set_xlim(-2, 410)
        ax.axvspan(t[8], t[10], color="#ffebc8", lw=0)
        ax.grid(axis="y", color="#dee8ea", lw=.75)
        ax.set_axisbelow(True)
        ax.spines[:].set_color("#bbcacc")
        ax.set_title(f"Desk 65   /   activation {key}", loc="left", fontsize=12, weight="bold")
        ax.step(np.r_[0, a], np.r_[0, command], color="#315b97", where="post", lw=2,
                label="Issued target")
        ax.plot(t, simulated, color="#488378", lw=2, ls="--", label="CL1271 replay")
        ax.plot(t, y, color="#bf451e", lw=2.4, marker="o", markersize=4, label="Recorded shoulder")
        for i in (8, 10):
            ax.annotate(f"{int(y[i])}", (t[i], y[i]), xytext=(0, 16), ha="center",
                        textcoords="offset points", color="#90300d", weight="bold",
                        bbox=dict(boxstyle="round,pad=.08", fc="white", ec="none", alpha=.85))
        ax.set_xticks(range(0, 401, 100))
        ax.set_yticks(range(-20, 1, 5))
        ax.set_xlabel("Time since activation (ms)")
    axes[0].set_ylabel("Relative shoulder position (counts)")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc="lower center",
               bbox_to_anchor=(.5, .003), frameon=False)
    return fig


if __name__ == "__main__":
    start = process_time()
    from io import BytesIO
    buffer = BytesIO()
    draw().savefig(buffer, format="svg", metadata={"Date": None})
    with (ROOT/"shoulder.svg").open("xb") as out:
        for line in buffer.getvalue().splitlines():
            out.write(line.rstrip()+b"\n")
    print(process_time()-start)
