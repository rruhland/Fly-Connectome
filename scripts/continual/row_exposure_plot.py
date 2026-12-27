"""CL1708. Draw the raw camera size discrepancy and a timing failure."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .row_exposure_score import ROOT, load


def plot():
    groups = load()
    trial = json.loads((ROOT / "resolution.json").read_bytes())["trials"]["56"]
    plt.rcParams.update({"font.size": 10, "svg.hashsalt": "CL1708", "svg.fonttype": "none",
                         "text.color": "#172e42", "axes.labelcolor": "#172e42",
                         "xtick.color": "#42576b", "ytick.color": "#42576b"})
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5))
    fig.subplots_adjust(left=.07, right=.98, bottom=.22, top=.74, wspace=.23)
    fig.text(.07, .91, "Two ways a camera can mislead the bounce observer",
             fontsize=16, fontweight="bold")
    fig.text(.07, .845, "Public Desk 65 marks and simulated scans of the same reconstructed paths",
             fontsize=11)
    for ax in axes:
        ax.grid(axis="y", color="#dce4e9", lw=.7)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#bac9d4")
        ax.tick_params(length=0, pad=6)
    a, b = axes
    a.set_title("First 150 ms   /   Largest reported radius", loc="left",
                fontsize=11, fontweight="bold", pad=12)
    a.axhspan(1.45, 1.8, color="#f9ebdc")
    a.text(51.03, 1.70, "Oversized", color="#934419")
    modes = [("desk", "Desk", "#192f47", "s"), ("global", "Simultaneous", "#7b8492", "o"),
             ("top", "Top first", "#008a80", "^"), ("bottom", "Bottom first", "#cc542a", "v")]
    for i, (key, title, color, symbol) in enumerate(modes):
        peak = [max(r["ratio"] for r in g[key] if 0 <= r["read"] < .15) for g in groups]
        a.scatter([n + (i - 1.5) * .13 for n in range(51, 59)], peak, color=color,
                  marker=symbol, s=38, label=title)
    a.set(ylim=(.7, 1.8), yticks=[.8, 1, 1.2, 1.45, 1.6], ylabel="Size / held radius",
          xlabel="Activation", xticks=range(51, 59))
    a.legend(loc="upper left", bbox_to_anchor=(-.06, -.26), frameon=False, ncol=4,
             fontsize=9, handletextpad=.25, columnspacing=.75)
    b.set_title("Activation 56   /   Picking a second low", loc="left",
                fontsize=11, fontweight="bold", pad=12)
    for key, title, color, symbol in [modes[1], modes[3], ("earlier", "8 ms earlier", "#684b9a", "D")]:
        record = trial["33"][key]
        x = [t[0] * 1000 for t in trial["times"]]
        y = record["gaps"]
        b.plot(x, y, color=color, label=title, linewidth=1.6, marker=symbol, markersize=4)
        j = x.index(record["lows"][1][0] * 1000)
        b.scatter(x[j], y[j], facecolors="none", edgecolors=color, s=140, lw=1.6)
    b.set(xlim=(230, 430), ylim=(1.32, 1.92), ylabel="Gap in held radii",
          xlabel="Frame timestamp (ms)", xticks=[260, 292, 324, 357, 388, 421])
    b.text(291, 1.825, "Circles mark detected lows", color="#42576b")
    b.legend(loc="upper left", bbox_to_anchor=(-.04, -.26), frameon=False, ncol=3,
             fontsize=9, columnspacing=.85)
    target = ROOT / "marks.svg"
    with target.open("x") as stream:
        fig.savefig(stream, format="svg", metadata={"Date": None})
    plt.close(fig)
    target.write_text("\n".join(s.rstrip() for s in target.read_text().splitlines())+"\n")


if __name__ == "__main__":
    plot()
