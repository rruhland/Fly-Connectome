"""Plot the measured size discrepancy and three synthetic reversals in CL1803."""
import argparse
import gzip
from io import BytesIO
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import desk_evidence as study, desk_evidence_separation as separation

FILE = study.ROOT / "size.png"
INK, MUTED, BLUE = "#183247", "#506779", "#226689"
GREEN, RED, FLOOR = "#007565", "#b03f14", "#eaf5ee"


def radii(film, public):
    yield "Desk 65", [x["ratio"] for d in public["groups"].values() for x in d["challenges"]]
    for mount, label in (("fast", "Base"), ("moved", "Moved")):
        for name in ("original", "gamma", "shaded"):
            slots = [r["exclude"] for d in film["streams"][mount][name] for r in d["trials"]]
            yield f"{label}  ·  {name}", [x["raw"][2]/x["prior"]["key"][-1] for x in slots if x["raw"]]


def reversals(report):
    for row in report["views"]["moved"]["shaded"]["rows"]:
        errors = row["curves"][row["selected"]]["errors"]
        if (errors["near"] is not None and errors["genuine"] is not None
                and abs(errors["near"]) <= .75 < abs(errors["genuine"])):
            yield f"{row['id']}   +{row['stamp_ms']:.0f} ms", abs(errors["near"]), abs(errors["genuine"])


def draw():
    film = json.loads(gzip.decompress(study.FILM.read_bytes()))
    data = json.loads(study.REPORT.read_bytes())
    more = json.loads(separation.REPORT.read_bytes())
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                         "xtick.color": MUTED, "ytick.color": INK, "axes.labelcolor": MUTED,
                         "axes.titlecolor": INK, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.left": False,
                         "axes.spines.right": False, "axes.edgecolor": "#b1c1cd"})
    fig, (left, right) = plt.subplots(ncols=2, figsize=(12.6, 5.65))
    fig.subplots_adjust(left=.147, right=.967, top=.715, bottom=.235, wspace=.47)
    fig.text(.04, .91, "Twelve oversized marks, six simulated views", weight="bold", fontsize=19)
    fig.text(.04, .845, "The recordings identify when to check. Only the simulations supply pixels to the observer.",
             color=MUTED, fontsize=11)
    for ax in (left, right):
        ax.tick_params(axis="both", length=0, pad=7)
        ax.grid(axis="x", color="#cad8de", alpha=.55, lw=.7)
        ax.set_axisbelow(True)
    left.set_title("Every visible simulated mark was smaller", loc="left", pad=12, fontsize=11)
    left.set(xlim=(.3, 1.75), xticks=[.4, .6, .8, 1., 1.2, 1.45, 1.6], ylim=(-.6, 6.65))
    left.set_xlabel("Detected radius / held radius", labelpad=8)
    left.axvline(1., color=INK, lw=1, ls="--")
    left.axvspan(1.45, 1.75, color="#fff1e9", zorder=0)
    tags = []
    for j, (name, sizes) in enumerate(radii(film, data["public"])):
        tags.append(f"{name}  ({len(sizes)})")
        color = RED if j == 0 else BLUE
        left.plot([min(sizes), max(sizes)], [6-j]*2, lw=2.3, color=color, alpha=.5)
        left.scatter(sizes, [6-j]*len(sizes), s=31, color=color, edgecolors="white", linewidths=.6, zorder=3)
    left.set_yticks(range(6,-1,-1), tags)
    right.set_title("The size check favored a closer substitute", loc="left", pad=12, fontsize=11)
    right.set(xlim=(0., 1.2), xticks=[0., .25, .5, .75, 1., 1.2], ylim=(-.6, 2.85))
    right.set_xlabel("Absolute radius error (px)", labelpad=8)
    right.axvspan(0., .75, color=FLOOR, zorder=0)
    right.axvline(.75, color=INK, ls="--", lw=1)
    right.text(.375, 2.49, "Accepted", color=GREEN, ha="center", weight="bold")
    right.text(.975, 2.49, "Rejected", color=RED, ha="center", weight="bold")
    labels = []
    for j, (name, near, genuine) in enumerate(reversals(more)):
        labels.append(name)
        right.plot([near, genuine], [2-j]*2, lw=1.6, color="#92acb5")
        for val, symbol, color in ((near, "D", RED), (genuine, "o", INK)):
            right.scatter([val], [2-j], marker=symbol, s=60, color=color, zorder=3)
            right.text(val, 1.65-j, f"{val:.3f}", ha="center", color=color, size=9)
    right.set_yticks([2,1,0], labels)
    fig.text(.04, .06, "Counts exclude missing detections. The orange band starts at 1.45.", size=9, color=MUTED)
    fig.text(.57, .12, "Moved mount with shading   ·   Side stamps after activation", size=9, color=MUTED)
    fig.text(.57, .057, "◆  Substitute 40 mm nearer", color=RED, size=10)
    fig.text(.786, .057, "●  Genuine simulated ball", size=10)
    out = BytesIO()
    fig.savefig(out, format="png", dpi=140)
    plt.close(fig)
    return out.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    data = draw()
    if args.record:
        with FILE.open("xb") as stream:
            stream.write(data)
    elif data != FILE.read_bytes():
        raise ValueError("Changed diagram")
