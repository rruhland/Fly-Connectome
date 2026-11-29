"""Actual paid movement diversity and split-powered-goal transfer."""

import numpy as np

from . import tt113_outgoing_families as tt
from .tt4_transfer_trial import _hash,_read,_write


def records(arm):
    if not arm["draws"]:return np.zeros((6,3))
    return np.array([[v["prior_landing_verified"],v["landed"],bool(v["geometry"] and v["geometry"][0]>=1.047)]
                     for v in arm["draws"]],dtype=float)


def choose(mats,cal):
    a=mats[:,cal].sum(1)
    # Do not buy guessed future comfort at an observed present scoring
    # loss or at fewer earned return/s in the calibration split.
    scores=np.where((a[:,0]>=a[0,0])&(a[:,1]>=a[0,1]),a[:,2]+.25*a[:,1],-1.)
    return int(np.argmax(scores))


def effect(x,ref):
    t=x["actual_departure"];u=ref["actual_departure"]
    a=x["actual_landing"]["location"];b=ref["actual_landing"]["location"]
    return dict(velocity_delta_mps=float(np.linalg.norm(np.asarray(t["velocity"])-u["velocity"])),
                landing_delta_m=float(np.linalg.norm(np.asarray(a[:2])-b[:2])),
                spin_delta_rad_s=float(np.linalg.norm(np.asarray(t["spin"])-u["spin"])))


def summarize(d):
    choices=[];groups=[]
    for case in d["rows"]:
        stock=case["attempts"][0]; baseline=records(stock)
        report=dict(id=case["case"]["id"],case=case["case"],paid=[],selections={}); groups.append(report)
        for a in case["attempts"]:
            desc=effect(a,stock) if a["draws"] else None
            report["paid"].append(dict(family=a["family"],actual_paid=bool(a["draws"]),
                                       legal=bool(a["paid"]),outcome=desc,by_goal=records(a).tolist()))
        for group in ("local","early_one","early","all"):
            c=[a for a in case["attempts"] if a is stock or group=="all" or a["family"]==group.replace("_one","")]
            if group=="early_one":c=c[:2]
            mats=np.array([records(a) for a in c])
            deltas=[]; played=[]
            for j,cal in enumerate((slice(0,3),slice(3,6))):
                chk=(slice(3,6),slice(0,3))[j]
                best=choose(mats,cal)
                delta=mats[best,chk]-baseline[chk]
                deltas.append(delta.mean(0)); played.append(dict(index=best,chosen=c[best]["family"],delta=delta.tolist()))
            report["selections"][group]=played
            choices.append((report["id"],group,np.mean(deltas,axis=0)))
    rollup={}
    for group in ("local","early_one","early","all"):
        delta=np.array([v for _,g,v in choices if g==group])
        if not len(delta):continue
        key=np.random.default_rng(1132881).integers(0,len(delta),size=(30000,len(delta)))
        rollup[group]=dict(actual_current_next_ordinary_gain=delta.mean(0).tolist(),
                         interval_q95=np.quantile(delta[key].mean(1),[.025,.975],axis=0).tolist())
    inventory={}
    for k in ("original","local","early"):
        rows=[a for r in groups for a in r["paid"] if a["family"]==k]
        if not rows:continue
        bounds={}
        for f in ("velocity_delta_mps","landing_delta_m","spin_delta_rad_s"):
            values=[a["outcome"][f] for a in rows if a["actual_paid"]]
            if values:bounds[f]=[min(values),float(np.median(values)),max(values)]
        actual=np.asarray([a["by_goal"] for a in rows])
        per_case=[a["by_goal"] for r in groups for a in r["paid"] if a["family"]==k]
        inventory[k]=dict(submitted=len(rows),paid=sum(a["actual_paid"] for a in rows),
                          departure_range_min_typical_max=bounds,paid_goals=actual.sum((0,1)).astype(int).tolist(),
                          one_current_and_next_evaluation_slots=len(per_case)*6)
    return dict(protocol=_hash(tt.PLAN),source=_hash(tt.OUT),complete=d["complete"],cases=groups,rollup=rollup,
                proposals=inventory,
                scope="Within-context achieved action effects from actual random fan-outs. Per fork winner uses only the other half of the independently powered common goals. Current failures cannot be called scored and are counted separately in each fixed family. This is not an optical context-selection deployment claim.")


if __name__=="__main__":
    result=summarize(_read(tt.OUT));_write(tt.ROOT/"summary.json",result)
    print(len(result["cases"]),result["rollup"],flush=True)
