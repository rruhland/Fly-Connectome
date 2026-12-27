"""Report fixed stop times and compare the isolated terminal replay."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import body_practice_stop as stop, body_practice_trials as trials

ROOT = trials.ROOT


def render(rows, roles, timing, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    q = np.array([r["q"] for r in rows])
    target = np.array([r["target"] for r in rows])
    error = abs(q[:, 1:]-target[:, :, None]).mean((0, 3))
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.6, 5), width_ratios=(1.5, 1))
    fig.subplots_adjust(top=.70, bottom=.20, left=.065, right=.973, wspace=.19)
    fig.text(.064, .91, "Tracking and braking on the same speed budget",
             fontsize=19, weight="bold", color="#152e45")
    fig.text(.065, .835, "192 movements on 24 mixed pairs of simulated arms   /   Lower error is better",
             fontsize=11, color="#50657a")
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#d9e2e8")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6, colors="#42566a")
    left.axvspan(16, 31, color="#ecf2f7", zorder=-1)
    left.set_title("Encoder error against the current target", loc="left", pad=13, weight="bold")
    right.set_title("Distance to the final target", loc="left", pad=13, weight="bold")
    left.set_ylabel("Mean absolute error in counts")
    left.set_xlabel("Read at 30 Hz")
    right.set_xlabel("Milliseconds after the last active read")
    left.set_xlim(1, 31)
    left.set_xticks([1, 5, 10, 16, 21, 26, 31])
    right.set_xticks(stop.MILLISECONDS[1:])
    right.set_ylabel("Simulated position error in counts")
    left.text(.72, .9, "Hold", color="#5e7080", transform=left.transAxes)
    entries = [
        ("raw", "Raw", "#475669", "-"),
        ("immediate", "Immediate brake", "#b67819", "-"),
        ("full", "One braking read", "#00786b", "-"),
        ("terminal_replay", "Immediate at final hold only", "#b73c58", "--"),
    ]
    for role, label, color, style in entries:
        index = roles.index(role)
        left.plot(np.arange(1, 32), error[:, index], color=color, ls=style, lw=2, label=label)
        right.plot(stop.MILLISECONDS[1:], timing["position"][1:, index], marker="o", color=color,
                   ls=style, lw=2, ms=4)
    fig.legend(loc="lower center", ncols=4, frameon=False, fontsize=10, handlelength=3)
    with output.open("xb") as f:
        fig.savefig(f, dpi=155, format="png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT/"brake.json.gz")
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    data = trials.read(args.source)
    rows = data["panels"]["brake"]
    timing = stop.timeline(rows)
    report = dict(milliseconds=stop.MILLISECONDS,
                  panels={"brake": dict(source=trials.digest(args.source), roles=data["roles"], **timing)})
    with (args.output/"brake_stops.json").open("x") as f:
        json.dump(report, f, allow_nan=False, default=lambda a: a.tolist(), separators=(",", ":"))
        f.write("\n")
    render(rows, data["roles"], timing, args.output/"stopping.png")


if __name__ == "__main__":
    main()
