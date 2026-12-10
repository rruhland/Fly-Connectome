"""Recount two disjoint prospectively assigned 24-streak cohorts of the same frozen TT553."""
from collections import Counter
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .tt4_transfer_trial import _read, _write, _hash
from .tt_rally_credit import rally_outcomes

RESULT = Path("artifacts/tt556_relative_replication")
ACQUISITION = Path("artifacts/tt565_committed_course")
STEPS = (1, 2, 3, 5, 10, 15, 20, 30, 50, 100)


def read_streak(panel, path):
    game = _read(path)
    points = game["points"]
    if not game["complete"] or points[-1]["reason"] != "arm_fault":
        raise ValueError("Unfinished streak")
    card = points[0]["card"]
    last = points[-1]
    delivery = last["placements"]["delivered"][-1]
    outcomes = [o for p in points for o in rally_outcomes(p["events"])]
    legal = sum(o["legal"] for o in outcomes)
    if legal != game["returns"] or legal != last["closing_count"]:
        raise ValueError("Mismatch between official earned landings and carried count")
    return dict(panel=panel, start=card["id"], width=card["exposure"], returns=legal,
                answers=sum(o["legal"] and o["powered"] for o in outcomes),
                terminal=last["terminal"]["reason"], touched=delivery["near_contact"] is not None,
                path=str(path), tape_sha256=_hash(path))


def stats(rows):
    return dict(n=len(rows), legal=sum(r["returns"] for r in rows), answered=sum(r["answers"] for r in rows),
                median=median(r["returns"] for r in rows), zeros=sum(r["returns"] == 0 for r in rows),
                reached={str(k):sum(r["returns"] >= k for r in rows) for k in STEPS},
                final_ball_touched=sum(r["touched"] for r in rows), terminal=dict(Counter(r["terminal"] for r in rows)))


def main():
    rows = [read_streak(name, directory / f"{prefix}-{i:02d}-{role}.json.gz")
            for directory, name, prefix, role in ((RESULT,"fresh evaluation","fresh","learned"),
                                                   (ACQUISITION,"paired acquisition","train","tt553"))
            for i in range(24)]
    if len({r["start"] for r in rows}) != 48 or any(sum(r["width"] == w for r in rows) != 24 for w in ("compact","lateral")):
        raise ValueError("Expected 48 distinct initial releases with balanced widths")
    groups = {"all":rows, **{w:[r for r in rows if r["width"] == w] for w in ("compact","lateral")},
              **{p:[r for r in rows if r["panel"] == p] for p in ("fresh evaluation","paired acquisition")},
              "immediate faults":[r for r in rows if r["returns"] == 0],
              "failed before five":[r for r in rows if r["returns"] < 5]}
    out = {group:stats(batch) for group,batch in groups.items()}
    _write(RESULT/"two-cohort-survival.json", dict(rows=rows, groups=out))
    fig, ax = plt.subplots(figsize=(8,4.2),layout="constrained")
    for key, color in (("compact","#087f75"),("lateral","#b85a2e")):
        scores = groups[key]
        x = range(41)
        ax.step(x,[sum(r["returns"] >= k for r in scores) for k in x],where="post",color=color,
                label=f"{key.capitalize()}  ·  24 starts",linewidth=2.3)
    ax.scatter([30],[12],marker="X",s=100,color="#212738",zorder=5,label="Median-30 reference (half of 24)")
    ax.set(xlim=(0,40),ylim=(-.5,24.8),xlabel="Legal arm returns reached in one streak",
           ylabel="Starts reaching this count",yticks=(0,4,8,12,16,20,24))
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.18)
    ax.set_title("How far the same direct arm gets on 48 distinct starts",loc="left",fontweight="bold")
    ax.legend(frameon=False,loc="upper right")
    fig.savefig(RESULT/"two-cohort-survival.png",dpi=160)
    plt.close(fig)
    print(out["all"], out["immediate faults"], out["failed before five"])


if __name__ == "__main__":
    main()
