"""CL1950. Display a measured-motion replay and the relative optical evidence."""
import argparse
import gzip
from hashlib import sha256
from io import BytesIO
import json
import sys

import numpy as np

from . import measured_mirror_score as score

INK = "#162d42"
MUTED = "#466174"
BLUE = "#135caa"
ORANGE = "#bd530c"
TEAL = "#007b69"
PURPLE = "#8a4aab"


def plot():
    from matplotlib.figure import Figure

    file = score.ROOT / "slide.json.gz"
    if sha256(file.read_bytes()).hexdigest() != "3c5be05bc51f7b656d582b1ce0286157db8c06ff1fd3c33b9b1a35c843a18b1b":
        raise ValueError("Unexpected sliding data")
    data = json.loads(gzip.decompress(file.read_bytes()))
    rows = {(r["id"], r["tilt"], r["spin"]): r["points"] for r in data["rows"]
            if not r["flex"] and r["age"] == 40}
    observations = dict(score.images())
    fig = Figure(figsize=(13., 9.6), dpi=120)
    def label(x, y, s, size=11, color=INK, weight="normal"):
        fig.text(x, y, s, fontsize=size, color=color, weight=weight, va="top")
    def panel(x, y, w, h):
        ax = fig.add_axes([x, y, w, h])
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2e8ed", lw=.85)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#ccd8df")
        ax.tick_params(length=0, colors=MUTED, pad=5, labelsize=9)
        return ax
    def optical(ax, key, axis):
        f = observations[key]
        first, last = f.lows()
        start = f.stamp_ms[first]
        for tilt, spin, c, style, name in (
                (0., None, BLUE, "-", "Level"),
                (4., None, TEAL, "-", "Tilt +4°"),
                (0., -25., PURPLE, "--", "Level with spin")):
            p = rows[(key, tilt, spin)]
            ax.plot([v["frame_ms"]-start for v in p], [v["simulated"][axis] for v in p],
                    color=c, lw=2.2, ls=style, label=name)
        ax.scatter(f.stamp_ms[first:last+1]-start, f.xy[first:last+1, axis],
                   c=INK, s=27, linewidths=.65, edgecolors="white", zorder=5, label="Observed")
    def legend(ax, n):
        ax.legend(ncol=n, frameon=False, fontsize=9.2, labelcolor=INK,
                  loc="upper left", bbox_to_anchor=(-.01, 1.17), borderaxespad=0.,
                  columnspacing=1.1, handlelength=1.8, handletextpad=.5)
    label(.054, .971, "CL1950    /    SO-101     •     DESK 65     /     OFFLINE REPLAY", 10, MUTED, "bold")
    label(.054, .938, "Measured motion leaves a sideways error", 23, INK, "bold")
    label(.054, .888, "The replay follows the recorded pitch joints. Two different collision assumptions reduce the error.", 12)
    label(.054, .832, "51    Paddle lift from joint readings  ·  mm", 13, INK, "bold")
    label(.546, .832, "52    Ball height above face  ·  held radii", 13, INK, "bold")
    arm = next(r for r in score.motors() if r.key == 51)
    ax = panel(.057, .572, .404, .188)
    ms = arm.motion.time_s*1000
    ax.axvspan(ms[6], ms[13], color="#edf2f6")
    ax.text(316, 8, "Pitch targets\nunchanged", color=MUTED, fontsize=10, ha="center")
    for role, color, style, name in (("measured", BLUE, "-", "Measured pitch"),
                                     ("target", ORANGE, "--", "Target by next read")):
        lift = score.model.kinematics(arm.replay(role).pitch_deg)[0][:, 2]*1000
        ax.plot(ms, lift, color=color, lw=2.3, ls=style, label=name)
    ax.scatter(ms, arm.published_mm, c=INK, s=25, linewidths=.65, edgecolors="white",
               zorder=5, label="Five-axis model")
    ax.set(xlim=(-4, 570), ylim=(-1, 33), xticks=range(0, 551, 100), yticks=range(0, 31, 10))
    ax.set_xlabel("Time from activation (ms)", color=MUTED)
    legend(ax, 3)
    ax = panel(.552, .572, .408, .188)
    optical(ax, 52, 1)
    ax.set(xlim=(-4, 280), ylim=(1., 6.4), yticks=[1, 2, 3, 4, 5, 6])
    ax.set_xlabel("Time from first observed low (ms)", color=MUTED)
    legend(ax, 4)
    label(.054, .49, "Ball position to the right of the face center  ·  held radii", 14, INK, "bold")
    label(.054, .458, "Same optical key as above. Each panel runs from the first to the second observed low on a common clock scale.", 10.8, MUTED)
    for j, key in enumerate(observations):
        x = .058 + .233*(j%4)
        y = .286 - .177*(j//4)
        ax = panel(x, y, .204, .115)
        label(x, y+.143, f"Attempt {key}", 10.5, INK, "bold")
        ax.axhline(0, c="#bbc9d4", lw=1)
        optical(ax, key, 0)
        ax.set(xlim=(-6, 312), ylim=(-4.4, 4.5), xticks=[0, 100, 200, 300], yticks=[-4, 0, 4])
    label(.054, .066, "Time from first observed low (ms)     •     Exposure age assumed 40 ms     •     Spin −25 rad/s with sliding friction", 10.1, MUTED)
    label(.054, .038, "One gap is missing in 53. The level simulation exits the disk before the second low in 58. Observed lows do not establish contact.", 10.1, MUTED)
    out = BytesIO()
    fig.savefig(out, format="png", dpi=120, facecolor="white")
    return out.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--png", action="store_true", help="Emit the figure on stdout")
    args = parser.parse_args()
    data = plot()
    if args.png:
        sys.stdout.buffer.write(data)
    elif (score.ROOT / "mirror.png").read_bytes() != data:
        raise ValueError("Figure differs")
    else:
        print("Verified figure")


if __name__ == "__main__":
    main()
