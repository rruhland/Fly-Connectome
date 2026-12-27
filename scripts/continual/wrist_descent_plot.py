"""CL1866. Compare two observation times and account for unavailable evidence."""
import gzip
import json
from pathlib import Path
from time import process_time

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path("artifacts/cl1866_wrist_descent")
INK, GRAY, BLUE, RED, FAINT = "#172f49", "#465e73", "#11776e", "#bc5122", "#dbe4ed"


def load(name):
    return json.loads(gzip.decompress((ROOT/f"{name}.json.gz").read_bytes()))


def chart():
    prior, early, audit = [load(k) for k in ("results", "early", "audit")]
    misses = {r["seed"]: r for r in prior["rows"] if r["panel"] == "recent" and not r["verified"]}
    sooner = {r["seed"]: r for r in early["rows"] if r["panel"] == "recent"}
    assert len(misses) == 5
    fig = Figure(figsize=(13, 6.1), dpi=145, facecolor="white")
    FigureCanvasAgg(fig)

    def label(x, y, text, size=11, weight="normal", color=INK):
        fig.text(x, y, text, va="center", color=color, fontsize=size, fontweight=weight)

    label(.035, .935, "A held ball can follow the predicted path", 21, "bold")
    label(.035, .860, "CL1866    /    The side view and earlier wrist marks predict the ball’s center in the wrist image. "
          "A match is within half a held radius.", color=GRAY)
    label(.035, .754, "Five releases with no activation", 14, "bold")
    label(.52, .754, "First apparent descent, including false scenes", 14, "bold")

    left = fig.add_axes([.103, .21, .355, .435])
    left.set_xlim(78, -5)
    left.set_ylim(-.52, 4.52)
    left.set_yticks(range(5), [str(k) for k in reversed(misses)])
    left.set_xticks([70, 60, 50, 40, 30, 20, 10, 0])
    left.set_xlabel("Time remaining before first simulated contact (ms)", color=INK, labelpad=10)
    left.axvspan(1000/30, 0, color="#eef2f6")
    left.axvline(1000/30, linestyle=(0, (4, 3)), lw=1, color=GRAY)
    left.axvline(0, color=INK, lw=1)
    for i, k in enumerate(reversed(misses)):
        l, r = sooner[k], misses[k]
        begin, end = l["lead_ms"], r["lead_ms"]
        left.plot([begin, end], [i, i], lw=2.2, color="#b2bfcb", zorder=1)
        for t, error, marker in ((begin, l["results"]["frozen"], "o"), (end, r["results"]["prior"], "s")):
            good = error <= .5
            left.scatter(t, i, s=77, color=BLUE if good else RED, edgecolors="white", marker=marker, zorder=3)
            left.annotate(f"{error:.2f}", (t, i), xytext=((-8 if t < 3 else 0), 9), textcoords="offset points",
                          ha="center", color=BLUE if good else RED, fontsize=9.5, weight="bold")

    markers = [Line2D([], [], color=c, linestyle="none", marker=m, markersize=8, label=title)
               for c, m, title in [(BLUE, "o", "Early match"), (BLUE, "s", "Clearance match"),
                                   (RED, "s", "Clearance miss")]]
    fig.legend(handles=markers, ncol=3, loc="center left", bbox_to_anchor=(.031, .692), frameon=False,
               columnspacing=1, handletextpad=.35, labelcolor=GRAY)
    label(.035, .049, "Numbers show error in radii. Shading marks the final 30 Hz interval.", 10, color=GRAY)

    right = fig.add_axes([.652, .21, .277, .435])
    legend = [Patch(color=c, label=t) for c, t in [(BLUE, "Match"), (RED, "Outside tolerance"), (FAINT, "Unavailable")]]
    fig.legend(handles=legend, ncol=3, loc="center left", bbox_to_anchor=(.514, .692),
               frameon=False, columnspacing=1.25, labelcolor=GRAY)
    captions, positions = [], []
    for i, (name, text, n) in enumerate((("transfer", "Releases", 48), ("negative", "False scenes", 192),
                                         ("hold", "Held controls", 8))):
        for j, method in enumerate(("early", "history")):
            row = audit["frozen"][name][method]
            y = 2.5*(2-i)+(1-j)
            a, b = row["within"], row["n"]
            assert 0 <= a <= b <= n
            captions.append(text if not j else "+ timing")
            positions.append(y)
            for start, stop, color in ((0, a, BLUE), (a, b, RED), (b, n, FAINT)):
                right.barh(y, 100*(stop-start)/n, left=100*start/n, height=.72, color=color)
            right.text(101.5, y, f"{a}/{n}", fontsize=10, color=INK, va="center")
    right.set_yticks(positions, captions)
    right.set_xlim(0, 102)
    right.set_ylim(-.65, 6.65)
    right.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    right.set_xlabel("Share of all offers in each group", color=INK, labelpad=10)
    for ax in (left, right):
        for edge in ax.spines.values():
            edge.set_visible(False)
        ax.tick_params(labelcolor=INK, length=0, labelsize=10, pad=8)
    label(.52, .049, "Timing adds side alignment and a three-mark check. No gate changed.", 10, color=GRAY)
    return fig


if __name__ == "__main__":
    start = process_time()
    chart().savefig(ROOT/"timing.png")
    print("CPU", process_time()-start)
