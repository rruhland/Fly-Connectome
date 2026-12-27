"""CL1864. Plot repeated recording masks on the same fixed simulated observations."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

ROOT = Path("artifacts/cl1864_arc_visibility")
METHODS = ("gaps", "end", "both", "extra")


def plot(data, dst):
    ids = sorted(data["totals"], key=int)
    rows = data["groups"][ids[0]]
    actual = [v["actual"]["n"] for pair in rows for v in pair.values()]
    pairs = [v["actual"]["n"] != pair["ordinary"]["actual"]["n"]
             for pair in rows for k, v in pair.items() if k != "ordinary"]
    assert (len(actual), sum(actual), len(pairs), sum(pairs)) == (141, 221, 69, 19)
    assert all(data["totals"][i]["full"] == data["totals"][ids[0]]["full"] for i in ids)
    baseline = data["totals"][ids[0]]["full"]
    ink, slate = "#172c41", "#445970"
    fig = plt.figure(figsize=(12.4, 7.8), facecolor="white")
    fig.text(.042, .924, "Early cutoffs hide more powered lifts than missing marks",
             weight="bold", fontsize=20, color=ink)
    fig.text(.043, .867, "Each Desk pattern is applied to the same 141 simulated records and 69 optical comparisons.",
             fontsize=12.3, color=slate)
    bottom, height = .198, .493
    fig.text(.043, .706, "Desk", color=slate, fontsize=11, weight="bold")
    fig.text(.152, .706, "End (ms)", color=slate, fontsize=11, weight="bold", ha="right")
    for j, key in enumerate(ids):
        y = bottom + height*(1.-(j+.5)/len(ids))
        fig.text(.046, y, key, fontsize=13, weight="bold", va="center", color=ink)
        fig.text(.152, y, f'{data["span"][key]:.2f}', ha="right", va="center", fontsize=12, color=slate)
    columns = [
        ("under", "Missed powered lifts", f'Full record misses {baseline["under"]} of 221 lifts',
         "#fff3e9", "#a63818", 100, .64),
        ("right", "Correctly ordered pairs", f'Full record gets {baseline["right"]} of 19 unequal pairs right',
         "#ecf6f4", "#00645e", 19, .66),
    ]
    for col, (field, title, subtitle, light, dark, maximum, threshold) in enumerate(columns):
        left, width = .172 + .409*col, .381
        fig.text(left, .804, title, weight="bold", fontsize=14, color=ink)
        fig.text(left, .767, subtitle, fontsize=11.3, color=slate)
        ax = fig.add_axes((left, bottom, width, height))
        values = np.array([[data["totals"][i][mode][field] for mode in METHODS] for i in ids])
        cmap = LinearSegmentedColormap.from_list(field, [light, dark])
        ax.imshow(values, vmin=0, vmax=maximum, cmap=cmap, aspect="auto", interpolation="nearest")
        ax.set_xticks(range(4), ["Gaps", "Cutoff", "Both", "+500 ms"], weight="bold")
        ax.xaxis.tick_top()
        ax.set_yticks([])
        ax.tick_params(length=0, pad=6, colors=slate, labelsize=11)
        ax.spines[:].set_visible(False)
        for j in np.arange(.5, len(ids)-1):
            ax.axhline(j, color="white", lw=2)
        for k in np.arange(.5, 3):
            ax.axvline(k, color="white", lw=2)
        for (j, k), value in np.ndenumerate(values):
            ax.text(k, j, str(value), fontsize=14, va="center", ha="center", weight="bold",
                    color="white" if value/maximum >= threshold else ink)
    fig.text(.043, .136, "Gaps remove marks. Cutoff drops later frames. The third column combines both changes.",
             fontsize=11.2, color=ink)
    fig.text(.043, .092, "+500 ms keeps the gaps and adds up to half a second of passive camera observations.",
             fontsize=11.2, color=ink)
    fig.text(.043, .043, "Frame cuts test timing sensitivity only. Actions and deadlines stay fixed. End times start at the first active write.",
             fontsize=10.4, color=slate)
    with dst.open("xb") as f:
        fig.savefig(f, format="png", dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"coverage.png")
    args = parser.parse_args()
    plot(json.loads(gzip.decompress((ROOT/"results.json.gz").read_bytes())), args.output)


if __name__ == "__main__":
    main()
