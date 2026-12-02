"""Map learned warnings to verified incoming locations and complete-point survival."""
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from . import tt272_reachable_coverage as area, tt322_early_risk as study
from .tt4_transfer_trial import _hash, _read, _write


def run():
    sources = study.timing.SOURCES
    lookup = _read(study.ROOT/"results.json")["first_two_searches_weak"]["held"]["rows"]
    warning = {(q["id"],q["leg"]): q["selected"] for q in lookup}
    poses = area.calibration()
    points, scores, undelivered = [], [], []
    for source in sources:
        raw = _read(source)
        replay_path = source.parent/"coverage"/source.name
        played = _read(replay_path)
        if played["source_sha256"] != _hash(source):
            raise ValueError("Reach replay predates original point")
        for g,row in zip(played["games"],raw["rows"],strict=True):
            if g["id"] != row["shot"]["id"] or g["score"] != [row["score"]["learner"],row["score"]["opponent"]]:
                raise ValueError("Mismatched complete game")
            scores.append((g["id"],g["score"][0]))
            for q in g["requests"]:
                if not q["delivery"]:
                    undelivered.append(dict(id=g["id"],leg=q["leg"],kind=q["outcome"]))
                    continue
                if q["xyz"] is None:
                    raise ValueError("Needs a spatially unresolved bin")
                points.append(dict(id=g["id"],leg=q["leg"],xyz=q["xyz"],paid=q["paid"],
                                   proof=q["proof"],warned=warning.get((g["id"],q["leg"]),False)))
    if len(scores)!=len(set(i for i,score in scores)) or len(points)!=226 or sum(p["paid"] for p in points)!=202:
        raise ValueError("Physical coverage lost or duplicated an assigned game or offer")
    grid = area.analyze(poses,[(p["id"],p["xyz"],p["paid"]) for p in points],area.GRIDS[0])
    zones = {}
    for z in ("low","mid","high"):
        for side in ("left","middle","right"):
            here = [q for q in points if (("low" if q["xyz"][2]<1 else "high" if q["xyz"][2]>=1.25 else "mid")==z
                and ("left" if q["xyz"][0]<-.25 else "right" if q["xyz"][0]>.25 else "middle")==side)]
            zones[f"{z}_{side}"] = dict(delivered=len(here), paid=sum(q["paid"] for q in here),
                                       warned_misses=sum(q["warned"] and not q["paid"] for q in here))
    thresholds=[1,5,15,30,50,100]
    survival={str(t):sum(n>=t for i,n in scores) for t in thresholds}
    _write(study.ROOT/"physical-map.json",dict(grid=grid,zones=zones,points=points,games=scores,
           survival=survival,undelivered_requests=undelivered,unserved=[
               dict(id=g["shot"]["id"],terminal=next((e for e in reversed(g["events"]) if e["kind"] in ("point","let","timeout")),None))
               for src in sources for g in _read(src)["rows"] if not g["placements"]["delivered"]]))
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10.2,4.8),width_ratios=[1.65,1],layout="constrained")
    for cell in grid["cells"]:
        if cell["supported"]:
            ax.add_patch(Rectangle((cell["ix"]*.1,cell["iz"]*.05),.1,.05,facecolor="#ecf0ee",
                                   edgecolor="white",lw=.8))
    for ok,label,color in [(True,"Legal return","#19786c"),(False,"Arm missed","#b3442c")]:
        v=np.array([q["xyz"] for q in points if q["paid"]==ok])
        ax.scatter(v[:,0],v[:,2],s=17 if ok else 42,marker="o" if ok else "x",lw=.4 if ok else 1.4,
                   c=color,alpha=.70 if ok else .95,label=label,zorder=2 if ok else 3)
    important=np.array([q["xyz"] for q in points if q["warned"] and not q["paid"]])
    ax.scatter(important[:,0],important[:,2],s=90,facecolors="none",edgecolors="#78432a",lw=.8,
               label="Miss flagged early",zorder=4)
    ax.axhline(1.,lw=.8,c="0.5",ls="--")
    ax.set(xlabel="Lateral position (m)",ylabel="Height (m)",title="Actual receiving locations",
           xlim=(-.54,.54),ylim=(.70,1.48),aspect="equal")
    ax.legend(loc="upper left",fontsize=8,framealpha=.92)
    counts=list(survival.values())
    bars=bx.barh(np.arange(len(counts)),counts,color="#39776f",height=.62)
    bx.set(yticks=np.arange(len(counts)),yticklabels=[str(t) for t in thresholds],
           ylabel="Legal arm returns in one point",xlabel="Games reaching this length (of 28)",
           title="Whole-game consistency",xlim=(0,28))
    bx.invert_yaxis()
    bx.bar_label(bars,labels=[str(x) for x in counts],padding=3)
    bx.spines[['right','top']].set_visible(False)
    fig.suptitle("Wider physical opponent · one frozen checkpoint · 28 distinct starts",fontweight="bold")
    fig.savefig(study.ROOT/"actual-shot-map.png",dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    run()
