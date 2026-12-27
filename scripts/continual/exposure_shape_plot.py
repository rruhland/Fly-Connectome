"""CL1713. Compare paired estimates at two causal reads."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .exposure_shape_pairs import OUTPUT


def plot():
    pairs = json.loads(OUTPUT.read_bytes())
    plt.rcParams.update({"font.size": 10, "svg.hashsalt": "CL1713", "svg.fonttype": "none",
                         "text.color": "#172e42", "axes.labelcolor": "#172e42",
                         "xtick.color": "#42576b", "ytick.color": "#42576b"})
    fig, ax = plt.subplots(figsize=(9.4, 4.8))
    fig.subplots_adjust(left=.10, right=.97, bottom=.24, top=.72)
    fig.text(.10, .90, "How much later does the livelier ball come back?",
             fontsize=15, fontweight="bold")
    fig.text(.10, .83, "Each pair starts from the same release. Dots use the full blur distribution.")
    x = np.arange(16)
    data = pairs["near"]["groups"]
    truth = [g["modes"]["shape"]["actual_ms"] for g in data]
    for idx in range(0, 16, 4):
        ax.axvspan(idx-.5, idx+1.5, color="#f0f4f6")
    ax.axhline(0, color="#9ca9b0", lw=1)
    ax.plot(x, truth, linestyle="none", marker="_", markersize=19, markeredgewidth=3,
            color="#1f3545", label="Actual interval difference")
    for name, color, label in (("near", "#d15d23", "First near-face image"),
                                ("next", "#00867e", "Following image")):
        values = [g["modes"]["shape"]["predicted_ms"] for g in pairs[name]["groups"]]
        ax.scatter(x, values, color=color, label=label, s=39)
    ax.set_xlim(-.5, 15.5)
    ax.set_xticks(x[::2]+.5, [str(g["room"]) for g in data[::2]])
    ax.set(xlabel="Camera pair   /   two releases per setup", ylabel="Time difference (ms)")
    ax.grid(axis="y", color="#dce4e9", lw=.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#bac9d4")
    ax.tick_params(length=0, pad=6)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.28), frameon=False, ncol=3)
    target = OUTPUT.with_name("separation.svg")
    with target.open("x") as f:
        fig.savefig(f, format="svg", metadata={"Date": None})
    plt.close(fig)
    target.write_text("\n".join(s.rstrip() for s in target.read_text().splitlines())+"\n")


if __name__ == "__main__":
    plot()
