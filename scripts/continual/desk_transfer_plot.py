"""CL1860. Show one-read shoulder support and changing-arm prediction errors."""
import argparse
import gzip
import io
import json
from time import process_time

import numpy as np

from .desk_transfer_score import ROOT


def plot(results, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    navy, teal, brown, muted = "#183249", "#057574", "#b34724", "#526578"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": navy, "axes.labelcolor": muted,
                         "ytick.color": muted, "xtick.color": muted,
                         "axes.spines.left": False, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.bottom": False})
    fig, (a, b) = plt.subplots(1, 2, figsize=(12., 5.15), dpi=150)
    fig.subplots_adjust(left=.075, right=.972, top=.745, bottom=.24, wspace=.32)
    fig.text(.048, .913, "The recorded shoulder exceeded every practiced forecast at 100 ms",
             fontsize=17, weight="bold")
    fig.text(.048, .85, "Eight recorded activations and matched simulated arms   /   "
             "Mean absolute errors and motion in encoder counts", color=muted, fontsize=10.3)
    a.set_title("Third shoulder increment, about 100 ms", loc="left",
                fontsize=11.8, pad=13, weight="bold", color=navy)
    row = results["audits"]["desk"][0]["early"][0]
    observed, ceiling = [np.array(row[k]).reshape(8, 5)[:, 2] for k in ("y", "hi")]
    pos = np.arange(8)
    a.axhline(0., lw=1.1, color="#9aaaba")
    a.vlines(pos, ceiling, observed, color="#b9c7d2", lw=2.)
    a.scatter(pos, observed, color=brown, s=40, zorder=4)
    a.scatter(pos, ceiling, color=teal, marker="s", s=36, zorder=4)
    a.set_xticks(pos, np.arange(51, 59))
    a.set_yticks([-1., -.5, 0., .5, 1.])
    a.set_xlim(-.5, 7.5)
    a.set_ylim(-1., 1.3)
    a.set_xlabel("Desk 65 activation", labelpad=7)
    a.legend(handles=[Line2D([], [], label=title, color=c, marker=m, ls="")
                      for title, c, m in (("Observed", brown, "o"),
                        ("Maximum of 256 learned responses", teal, "s"))],
             loc="upper center", bbox_to_anchor=(.5, -.24), frameon=False,
             ncols=2, fontsize=9, columnspacing=1., handletextpad=.4)
    b.set_title("First five predictions across three joints", loc="left",
                fontsize=11.8, pad=13, weight="bold", color=navy)
    data = summary["forecasts"]
    labels = ["Desk 51–58", "First switch", "First return"]
    for role, color, offset, label in (("free", teal, -.17, "Free fit on earlier movements"),
                                       ("carry", navy, .17, "CL1849 carry")):
        z = [data[group][window]["1"][role]["early"] for group, window in
             (("desk", "later"), ("switch", "change"), ("switch", "restored"))]
        bars = b.bar(np.arange(3)+offset, z, color=color, width=.31, label=label)
        b.bar_label(bars, fmt="%.2f", padding=4, fontsize=9.5, color=color)
    b.set_xticks(np.arange(3), labels)
    b.set_yticks([0., .5, 1., 1.5, 2., 2.5])
    b.set_ylim(0., 2.55)
    b.set_xlabel("Recorded arm                         Simulated changes", labelpad=7)
    b.legend(loc="upper center", bbox_to_anchor=(.5, -.24), frameon=False,
             ncols=2, fontsize=9, columnspacing=1., handletextpad=.5)
    for axis in (a, b):
        axis.set_axisbelow(True)
        axis.tick_params(length=0., pad=5.)
        axis.grid(axis="y", color="#e5eaf0", lw=.85)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", metadata={"Software": "CL1860"})
    plt.close(fig)
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    image = plot(json.loads(gzip.decompress((ROOT/"results.json.gz").read_bytes())),
                 json.loads((ROOT/"summary.json").read_bytes()))
    path = ROOT/"response.png"
    if args.record:
        with path.open("xb") as f:
            f.write(image)
    elif path.read_bytes() != image:
        raise ValueError("Image mismatch")
    print("CPU", process_time())


if __name__ == "__main__":
    main()
