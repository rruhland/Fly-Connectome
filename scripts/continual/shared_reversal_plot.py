"""CL1895. Post hoc paired outcomes including the openings a reversal displaced."""
import json

from .shared_reversal_replay import ROOT, DATA, read

FILE = ROOT / "changes.json"
NAMES = dict(development="Prior", varied="Varied", raised40="+40 mm", raised80="+80 mm")


def changes(source):
    out = []
    for name, part in source["rows"].items():
        for r in part:
            a, b = r["base"], r["camera"]
            if a["n"] == b["n"]:
                continue
            def events(d):
                return [dict(speed=1000*h[0], rise=1000*h[1], time=h[3]) if h[3]>0 else None
                        for h in d["hits"][1:3]]
            out.append(dict(panel=name, seed=r["seed"], delta=b["n"]-a["n"],
                            base=events(a), camera=events(b),
                            floor=b["floor"]-a["floor"], strong=b["strong"]-a["strong"],
                            changed=b["issue"], measured=b["moved"]))
    return out


def plot(rows):
    import matplotlib.pyplot as plt
    import numpy as np

    ink, grey, green, red = "#14374d", "#526c7e", "#097768", "#ad461e"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "xtick.color": ink, "ytick.color": ink,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                         "axes.edgecolor": "#bdcbd1"})
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.2))
    fig.subplots_adjust(top=.75, left=.212, right=.96, bottom=.16, wspace=.12)
    fig.text(.045, .92, "Earlier recovery spent height on the first lift", size=18, weight="bold")
    fig.text(.045, .862, "All nine changes in powered-hit count across 132 offers. Circles mark the reference, arrows the camera revision.",
             color=grey, size=11)
    order = sorted(rows, key=lambda d: d["base"][0]["rise"])
    for i, ax in enumerate(axes):
        ax.set_title(("First powered opportunity", "Next opportunity")[i]+"  ·  rise in mm",
                     weight="bold", pad=14, loc="left")
        ax.set_ylim(-.55, len(rows)-.45)
        ax.set_xlim(0, 90)
        ax.set_xticks([0, 15, 30, 45, 60, 75, 90])
        ax.set_yticks(np.arange(len(rows)), [f'{NAMES[d["panel"]]}     {d["seed"]}' if i==0 else "" for d in order])
        ax.tick_params(length=0, pad=6)
        ax.axvline(45, color=ink, linestyle="--", lw=1.1)
        for j, r in enumerate(order):
            ax.axhline(j, color="#e8edf0", zorder=-1)
            if len(r["base"]) <= i or r["base"][i] is None:
                ax.text(4, j, "No contact", va="center", color=grey)
                continue
            a, b = r["base"][i]["rise"], r["camera"][i]["rise"]
            color = green if r["delta"]>0 else red
            ax.scatter([a], [j], color=grey, zorder=5, s=24)
            ax.annotate("", (b,j), (a,j),
                        arrowprops=dict(arrowstyle="-|>", lw=2., color=color, shrinkA=0, shrinkB=0))
    fig.text(.046, .045, "Four new pairs", color=green, weight="bold")
    fig.text(.20, .045, "Five lost openings", color=red, weight="bold")
    fig.text(.38, .045, "Dashed line at 45 mm. Heights are available only to the evaluator.", color=grey)
    fig.savefig(ROOT/"tradeoff.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    records = changes(read(DATA))
    if FILE.exists():
        assert json.loads(FILE.read_bytes()) == records
    else:
        with FILE.open("x") as f:
            json.dump(records, f, indent=2)
            f.write("\n")
    plot(records)
