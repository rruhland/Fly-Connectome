"""CL1902. Evaluate timely predictions, effects and motion across repeat and switch."""
from pathlib import Path
import gzip
import json

import numpy as np
from . import repeat_damping_memory as actor
from . import shared_reversal_score as previous

ROOT = Path("artifacts/cl1902_repeat_damping")
RESULT = ROOT/"results.json.gz"
REPORT = ROOT/"summary.json"


def target(r):
    h = r["base"]["hits"]
    if r["forecast"] is None or len(h)<2 or not r["when"]<h[1][3]<r["deadline"]:
        return None
    return 1000*h[1][1]


def errors(records):
    valid = [(r,target(r)) for r in records if target(r) is not None]
    if not valid:
        return dict(n=0)
    y = np.asarray([h for r,h in valid])
    estimate = {k:np.array([r["forecast"]["values"][k] for r,h in valid]) for k in actor.PREDICTIONS}
    err = {k:abs(v-y) for k,v in estimate.items()}
    labels = np.array([abs(r["lesson"]-h) for r,h in valid if r["lesson"] is not None])
    groups = np.array([r["history"] for r,h in valid])
    def omission(k):
        d = err[k]-err["carry"]
        keep = [(d[groups!=g]).mean() for g in set(groups) if (groups!=g).any()]
        return min(keep) if keep else None
    return dict(n=len(y),actual=y.mean(),label=[len(labels),labels.mean() if len(labels) else None],
                corrected=sum(r["forecast"]["count"]>0 for r,h in valid),
                mae={k:v.mean() for k,v in err.items()},omit={k:omission(k) for k in ("nominal","latest")},
                bias={k:(v-y).mean() for k,v in estimate.items()})


def outcomes(rows,k):
    a = [r[k] for r in rows]
    n = np.array([v["n"] for v in a])
    ref = np.array([r["base"]["n"] for r in rows])
    d = n-ref
    motion = [v["motion"] for v in a if v["motion"]]
    tail = [v["complete"] for v in a if v["complete"] is not None]
    groups = [d[[r["history"]==g for r in rows]].sum() for g in range(4)]
    return dict(n=n.sum(),active=len(motion),median=np.median(n),
                by_offer=n.reshape(-1,6).sum(0),by_group=groups,omit=d.sum()-max(groups),
                scores=(n[:,None]>=np.arange(1,9)).sum(0),
                delta=[d.clip(min=0).sum(),-d.clip(max=0).sum()],
                lost=[sum((n<i)&(ref>=i)) for i in (1,2,4)],
                gained=[sum((n>=i)&(ref<i)) for i in (1,2,4)],
                **{f:sum(v[f] for v in a) for f in ("floor","high","strong","before_issue","before_move")},
                changed=sum(v["first"] is not None for v in a),
                measured=previous.motion(motion,"measured"),issued=previous.motion(motion,"issued"),
                tail=[len(tail),np.mean(tail) if tail else None])


def analyze(rows):
    cues = [r for r in rows if r["cue"] is not None]
    stats = {key:errors([r for r in rows if r["i"]%6 in indices]) for key,indices in
             dict(all=range(6),later=range(1,6),first=[0],repeated=[1,3,5],change=[2],restore=[4]).items()}
    return dict(offers=len(rows),cues=len(cues),lessons=sum(r["lesson"] is not None for r in rows),
                error=stats,control={k:outcomes(rows,k) for k in actor.ROLES})


def compare(rows):
    result = {}
    for slot in range(3):
        pairs = [(a["impulses"][slot],b["impulses"][slot]) for a,b in zip(
            rows["constant"],rows["speed"],strict=True) if min(len(a["impulses"]),len(b["impulses"]))>slot]
        result[str(slot)] = dict(n=len(pairs),closing=np.median([b["closing"] for a,b in pairs]),
                           coefficient=np.median([b["coefficient"] for a,b in pairs]),
                           gap=np.median([abs(a["coefficient"]-b["coefficient"]) for a,b in pairs]))
    return result


def main():
    data = json.loads(gzip.decompress(RESULT.read_bytes()))
    rows = data["rows"]
    report = {k:analyze(r) for k,r in rows.items()}
    for name,keys in (("fixed",("constant","speed")),("switch",("constant_first","speed_first"))):
        report[name] = analyze(rows[keys[0]]+rows[keys[1]])
    out = dict(report=report,pairs=compare(rows))
    encoded = json.dumps(out,default=lambda x:x.tolist(),allow_nan=False,indent=2)+"\n"
    if REPORT.exists():
        assert encoded==REPORT.read_text()
    else:
        REPORT.write_text(encoded)


if __name__=="__main__":
    main()
