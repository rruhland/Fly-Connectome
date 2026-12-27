"""CL1734. Four examples of where the timing margin goes."""
from pathlib import Path

import numpy as np

from . import level_exchange as study


def draw(target: Path):
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update({"svg.hashsalt": "cl1734", "font.size": 11, "svg.fonttype": "none"})
    src = study.grade.read(study.ROOT/"speed.json.gz")
    traces = {r["seed"]: r["data"] for r in src["rows"]}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    fig.subplots_adjust(left=.088, right=.975, bottom=.15, top=.78, wspace=.24, hspace=.46)
    fig.text(.055, .946, "An angle change can cost a lift even on identical commands",
             weight="bold", color="#142d45", fontsize=18)
    fig.text(.055, .902, "Four simulated drops  •  Each dot is one replay with the same "
             "movement and a different release time.", color="#41556b", fontsize=12)
    specs = (
        (172611, 1, 1, "First lift falls below 45 mm", "Rise (mm)", 45, (35, 53)),
        (172624, 1, 0, "Late arrivals miss the speed cutoff", "Speed (mm/s)", 50, (40, 90)),
        (172614, 3, 0, "Rotation adds less speed at contact", "Speed (mm/s)", 50, (25, 80)),
        (172630, 3, 2, "Ball misses the face on the third lift", "Radius (mm)", 76, (30, 115)),
    )
    actors = (("000", "Original", "#24466b", "o"), ("100", "Angle only", "#ca5c22", "s"),
              ("111", "Full drift learner", "#008374", "D"))
    phase = np.array(study.TICKS)*1000/600
    for ax, (seed, idx, field, label, ylabel, threshold, bounds) in zip(axes.flat, specs, strict=True):
        fail = bounds[1] if field == 2 else bounds[0]
        ax.axhspan(threshold, fail, fc="#f4eae6")
        ax.axhline(threshold, c="#926e5b", ls="--", lw=1)
        ax.axvline(0, c="#b1bbc5", lw=1)
        for key, name, color, shape in actors:
            h = traces[seed][key]
            y = [(v[idx][field]*1000 if len(v)>idx else np.nan) for v in h]
            ax.plot(phase, y, color=color, marker=shape, ms=4.5, label=name, lw=1.65)
        ax.set(xlim=(-10.6, 10.6), ylim=bounds, xticks=[-10, -5, 0, 5, 10], ylabel=ylabel)
        ax.set_title(label, loc="left", fontsize=12, fontweight="bold", color="#142d45", pad=11)
        ax.set_title(str(seed), loc="right", fontsize=10, color="#41556b", pad=11)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#8999aa")
        ax.tick_params(colors="#41556b", length=3)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, loc="center left",
               bbox_to_anchor=(.042, .851), ncol=3, handlelength=2)
    fig.text(.695, .843, "Shaded area fails this check", color="#926e5b")
    fig.text(.5, .087, "Advance of free flight (ms)", ha="center", color="#142d45", fontsize=12)
    fig.text(.055, .034, "At 172614 the original misses an earlier lift at the last five offsets. "
             "Radii above 76 mm use an extended plane.", fontsize=10, color="#41556b")
    fig.savefig(target, metadata={"Date": None})
    plt.close(fig)
    target.write_text("\n".join(line.rstrip() for line in target.read_text().splitlines())+"\n")


if __name__ == "__main__":
    draw(study.ROOT/"crossings.svg")
