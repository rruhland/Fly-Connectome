"""CL2124. Compare matched legal returns, displacement, timing and movement."""
from pathlib import Path
import sys
import numpy as np

from . import ascent_look124_check as experiment, high_drive113_stats as stats
from .ascent_look124_check import ROOT, checked,save,FILES

ARMS = ("held","drive","late","reverse")


def assess(rows):
    if not rows:
        return dict(count=0)
    proof = [dict(r,results={k:v for k,v in r["results"].items() if k in ARMS[:2]}) for r in rows]
    score = stats.assess(proof)
    mask = {k:np.array([stats.role(r,k)["checks"] for r in rows])[:,:,1] for k in ARMS}
    for k in ARMS[2:]:
        m = mask[k]
        score[k] = dict(legal=int(m[:,0].sum()),stable=int(m.all(1).sum()),sensitivity=int(m.sum()),
             saved=int((m[:,0]&~mask["held"][:,0]).sum()),lost=int((~m[:,0]&mask["held"][:,0]).sum()))
    return score


def movement(r):
    held,drive = (r["results"][k] for k in ARMS[:2])
    def geometry(v):
        a = v["grades"][0]["approach"]
        gap = np.subtract(a[1:4],a[4:7])
        n = np.array(a[7:10])
        tangent = 1000.*(gap-n*(gap@n))
        return dict(height=float(tangent[2]),radius=float(np.linalg.norm(tangent)),
                    legal=v["grades"][0]["win"],time=a[0]*60.)
    h,d = geometry(held),geometry(drive)
    lead = h["time"]-r["change"]
    n = min(int(min(h["time"],d["time"])),len(held["q"])-1,len(drive["q"])-1)
    step = 5.2/60.
    request = np.subtract(drive["tape"][:n],held["tape"][:n]).sum(0)*step
    received = np.subtract(drive["q"][n],held["q"][n])
    return dict(index=r["index"],alert=r["signal"],lead=lead,
          delayed=None if r["delay"] is None else h["time"]-r["delay"],held=h,drive=d,
          request=request.tolist(),measured=received.tolist(),saved=d["legal"] and not h["legal"],
          lost=h["legal"] and not d["legal"])


def study(rows):
    selected = [r for r in rows if r["change"] is not None]
    change = [movement(r) for r in selected]
    def summarize(cases):
        def summary(f):
            return stats.quantiles([f(r) for r in cases])
        return dict(n=len(cases),lead=summary(lambda r:r["lead"]),
             delayed=stats.quantiles([r["delayed"] for r in cases if r["delayed"] is not None]),
             requested=summary(lambda r:r["request"][3]),measured=summary(lambda r:r["measured"][3]),
             height=summary(lambda r:r["held"]["height"]-r["drive"]["height"]),
             radius=summary(lambda r:r["held"]["radius"]-r["drive"]["radius"]))
    groups = sorted({r["index"][0] for r in rows})
    return dict(all=assess(rows),affected=assess(selected),motion=change,
              effect=summarize(change),saved=summarize([r for r in change if r["saved"]]),
              groups={name:assess([r for r in rows if r["index"][0]==name]) for name in groups})


def reference(stage):
    data = checked(FILES[stage],set())
    scores = study(data["rows"])
    for label,r in (("all",scores["all"]),("affected",scores["affected"]),*scores["groups"].items()):
        if r["count"]:
            print(label,r["count"],*[(r[k]["legal"],r[k]["stable"],r[k]["sensitivity"]) for k in ARMS],
             r["nominal"],r["individual"],*[round(r[k]["approach"]["measured"]["jerk"]) for k in ARMS[:2]])
    print(scores["effect"],flush=True)


if __name__=="__main__":
    sys.setrecursionlimit(8200)
    reference(sys.argv[1])
