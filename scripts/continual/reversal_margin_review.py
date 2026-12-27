"""CL1899. Matched margin diagnostics on already observed histories."""
import json

import numpy as np

from .reversal_margin_score import DATA, ROOT, earlier, errors

RESULT = ROOT/"review.json"


def review(data):
    out = {}
    for name, rows in data["rows"].items():
        def delta(rs):
            present = errors(rs)["all"]
            return present["nominal"]["mae"]-present["prior"]["mae"]
        omit = [delta([r for r in rows if r["history"] != k]) for k in sorted({r["history"] for r in rows})]
        cues = [r for r in rows if r["cue"]]
        def margin(item):
            hits = item["base"]["hits"]
            if len(hits) < 2 or hits[1][3] >= item["deadline"]:
                return None
            return 1000*(hits[1][3]-item["when"])
        lead = [margin(r) for r in cues if margin(r) is not None]
        out[name] = dict(omit=omit, median_ms=float(np.median(lead)), more_than_two=sum(t>2000/30+1.e-7 for t in lead),
                         zero=sum(r["forecast"]["scale"]["prior"]==0 for r in cues),
                         full=sum(r["forecast"]["scale"]["prior"]==1 for r in cues))
    paired = []
    for a,b in zip(data["rows"]["raised80"],data["rows"]["aim"],strict=True):
        assert a["seed"] == b["seed"]
        if a["cue"] is not None and b["cue"] is not None:
            paired.append(dict(seed=a["seed"], shift=b["forecast"]["prior"]-a["forecast"]["prior"],
                               score=b["prior"]["n"]-a["prior"]["n"]))
    return dict(panels=out,paired=paired)


def plot(rows):
    import matplotlib.pyplot as plt

    ink, grey, green, red = "#14374d", "#526c7e", "#05796d", "#b14624"
    plt.rcParams.update({"font.size": 11, "text.color": ink, "xtick.color": ink, "ytick.color": ink,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bdcbd1",
                         "axes.labelcolor": ink})
    fig, axes = plt.subplots(1,2,figsize=(11,6.2))
    fig.subplots_adjust(top=.75, left=.09, right=.96, bottom=.23, wspace=.23)
    fig.text(.055,.92,"A high predicted rise still left one opening at risk",size=18,weight="bold")
    fig.text(.055,.858,"Each point is one eligible offer with a second physical contact. The diagonal marks exact prediction.",
             color=grey, size=11)
    for ax, key, title in zip(axes, ("varied","aim"), ("Varied arms and cameras","Higher release with camera adjustment"), strict=True):
        ax.axvspan(50,68, color="#e4f2f2", zorder=-2)
        ax.axhline(45, color="#657785",linestyle=":",linewidth=1.1)
        ax.plot([0,115],[0,115],color="#99a9b4",linestyle="--",lw=1.1)
        for r in rows[key]:
            b, p = r["base"], r["prior"]
            if not r["forecast"] or len(b["hits"])<2 or b["hits"][1][3]>=r["deadline"]:
                continue
            x,y = r["forecast"]["prior"], 1000*b["hits"][1][1]
            d = p["n"]-b["n"]
            shade = green if d>0 else red if d<0 else grey
            ax.scatter(x, y, s=67 if d else 40, c=shade, edgecolors="white", linewidths=.7,
                       marker="^" if d>0 else "v" if d<0 else "o", zorder=3 if d else 2)
            if d:
                offset = {188412:(6,-9),188417:(8,-5),188420:(-26,8),188422:(5,-6)}[r["seed"]]
                ax.annotate(str(r["seed"]), (x,y), textcoords="offset points", xytext=offset,
                            fontsize=9, color=shade, weight="bold")
        ax.set_xlim(0,116)
        ax.set_ylim(0,116)
        ax.set_xticks([0,25,50,68,90,110])
        ax.set_yticks([0,25,45,65,85,105])
        ax.set_title(title, loc="left", fontsize=12, pad=10, weight="bold")
        ax.tick_params(length=0,pad=6)
        ax.set_xlabel("Predicted rise (mm)",labelpad=7)
    axes[0].set_ylabel("Unchanged rise in simulation (mm)", labelpad=8)
    fig.text(.062,.09,"▲  Pair gained",color=green,weight="bold")
    fig.text(.217,.09,"▼  Opening lost",color=red,weight="bold")
    fig.text(.384,.09,"●  No score change",color=grey,weight="bold")
    fig.text(.590,.09,"Shading marks the 50–68 mm blend.", color=grey)
    fig.text(.061,.038,"The model learned from earlier camera arcs. Each action comparison keeps its original camera history fixed.",
             color=grey,fontsize=10)
    fig.savefig(ROOT/"rise.png",dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    records = earlier.read(DATA)
    stats = review(records)
    if RESULT.exists():
        assert json.loads(RESULT.read_bytes()) == stats
    else:
        with RESULT.open("x") as f:
            json.dump(stats,f,indent=2)
            f.write("\n")
    print(stats)
    plot(records["rows"])
