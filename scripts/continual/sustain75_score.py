"""Reissue all public samples. Score only events before expiry."""
from collections import Counter
from pathlib import Path
from time import process_time
import json

import numpy as np

from . import sustain75_live as session, desk_stress49_reissue as audit
from . import response_rate39_report as prior
from .sustain75_live import ROOT,delivery,live
from .response_rate39_report import base
EARLIER=Path("artifacts/cl2065_return_cycle/proxy-same.json.gz")


def check_bounds(row):
    u=np.asarray(row["command"])
    enabled=np.array([line[5] for line in row["log"]],bool)
    assert u.shape==(60,5) and enabled.shape==(60,)
    assert not u[:,[0,4]].any() and np.max(abs(u))<=34
    rate=np.diff(u,axis=0,prepend=np.zeros((1,5)))
    assert (abs(rate)<=8).all() and not rate[~enabled].any()
    acceleration=np.diff(rate,axis=0,prepend=np.zeros((1,5)))
    assert (abs(acceleration[enabled])<=4).all()
    assert int(enabled.sum())==max(0,row["end"]-row["start"])


def replay(data):
    groups=data["groups"]
    weights=session.weights()
    count=0
    n=data["rooms"]
    per=8 if data["scope"]=="proxy-same" else 6
    assert tuple(groups)==session.ROLES and n==session.PANELS[data["scope"]]
    for key,rows in groups.items():
        assert len(rows)==per*n
        for idx,r in enumerate(rows):
            i,j=divmod(idx,per)
            assert (i,j)==(r["i"],r["j"])
            if not j:
                state=session.memory(key)
            assert r["before"]==state.save()
            learner=session.issue(key,state,weights)
            reading,tape=audit.reissue(r["log"],learner)
            assert tape==r["command"] and r["traces"]==getattr(learner,"traces",[])
            assert json.loads(json.dumps(live.records.bank.pack(reading)))==r["reading"]
            session.finish(key,state,reading)
            assert r["after"]==state.save()
            check_bounds(r)
            for metric,h in (("combined",.045),("combined50",.05),("small",.025)):
                assert base.score.streak(r["hits"][:len(r["clearance"])],r["clearance"],h)==r[metric]
            count+=len(tape)
    assert count==data["ticks"]
    return count


def failure(row,threshold):
    """What interrupted the next success, conditional on reaching threshold?"""
    encounter=threshold+1  # zero based, skip the initial impact
    if row["combined"]>threshold:
        return "success"
    if len(row["clearance"])<=encounter:
        if len(row["hits"])>encounter:
            return "after_expiry"
        return "horizon" if row["end"]==60 else "absent"
    if row["hits"][encounter][0]<=.05:
        return "insufficient_lift"
    if row["clearance"][encounter][1]<.045:
        return "insufficient_height"
    raise AssertionError("A successful contact was dropped")


def periods(rows):
    """Retrospective timing checks, never exposed as sensor input."""
    discrepancies=[]
    count=0
    for r in rows:
        hits=r["hits"][:len(r["clearance"])]
        if not r["traces"]:
            continue
        count+=int(r["traces"][-1][4]-r["traces"][0][4])
        for a,b in zip(hits,hits[1:]):
            fresh=[sample for sample in r["traces"] if sample[0]<=a[3]]
            if fresh:
                delta=b[3]-a[3]
                discrepancies.append([delta,abs(fresh[-1][3]-delta),abs(.26-delta)])
    return dict(writes=count,n=len(discrepancies),actual_adaptive_error_prior_error=base.average(discrepancies))


def targets(rows):
    """How far below the higher user goal did each earned lift end?"""
    stats=[]
    offers=Counter()
    for r in rows:
        hits=r["hits"][:len(r["clearance"])]
        n=base.score.streak(hits,r["clearance"],.16)
        offers[n]+=1
        for j in range(1,r["combined"]+1):
            h=hits[j]
            stats.append([h[0]*1e3,h[1]*1e3,r["clearance"][j][1]*1e3,h[2]*1e3])
    return dict(reach_160mm=offers,total=len(stats),median_speed_rise_combined_radius=(
        np.round(np.median(stats,axis=0),3).tolist() if stats else None))


def summary(rows):
    s=base.grade(rows,True)
    s.update(waiting=sum(not r["active"] for r in rows),
             powered_initial=sum(bool(r["clearance"]) and r["hits"][0][0]>.05
                                 and r["clearance"][0][1]>=.045 for r in rows),
             through_cap=sum(r["reason"]=="timeout" and r["combined"]>0 for r in rows),
             score_histogram=Counter(r["combined"] for r in rows),
             next_after=[Counter(failure(r,k) for r in rows if r["combined"]>=k)
                         for k in (1,2,3,4)],
             periods=periods(rows),targets=targets(rows))
    return s


def axes(rows):
    """Five requested and modeled axes, matching the 60 reads of the earlier audit."""
    command=np.asarray([r["command"] for r in rows])
    u=np.concatenate([np.zeros((len(rows),1,5)),command],axis=1)
    q=np.zeros_like(u)
    q[:,:,1:4]=np.asarray([r["observed_pitch"][:61] for r in rows])
    axes={}
    for name,z in (("issued",u),("measured",q)):
        axes[name]=[base.average(live.s.audit.motion(z[:,:,i:i+1]).tolist()) for i in range(5)]
    moving=[i for i,r in enumerate(rows) if r["active"]]
    stops=np.array([rows[i]["end"] for i in moving])
    if moving:
        v=np.diff(u,axis=1)
        last=v[moving,stops-1]
        axes.update(n=len(moving),abrupt_hold=int((abs(last)>4).any(axis=1).sum()),
                    mean_last_abs_rate=base.average(abs(last).tolist()))
    return axes


def section(rows):
    selected=rows["carry"]
    results={k:summary(group) for k,group in rows.items()}
    differences={key:prior.contrast(selected,group) for key,group in rows.items() if key!="carry"}
    return dict(results=results,comparison=differences)


def evaluate(label):
    data=delivery.read(ROOT/(label+".json.gz"))
    count=replay(data)
    if label=="proxy-same":
        archived=delivery.read(EARLIER)["groups"]["older"]
        for a,b in zip(data["groups"]["older"],archived,strict=True):
            for field in ("start","end","command","observed_pitch","hits","clearance","combined"):
                assert a[field]==b[field]
    groups=data["groups"]
    phases={"all":lambda r:True,"first":lambda r:r["j"]==0,"later":lambda r:r["j"]>0}
    if label=="varied":
        phases.update(mixed=lambda r:r["i"]<8, nonlinear=lambda r:8<=r["i"]<16,
                      favorable=lambda r:r["i"]>=16)
    breakdown={k:section({key:[r for r in rows if keep(r)] for key,rows in groups.items()})
               for k,keep in phases.items()}
    a=breakdown["all"]["results"]
    new,old=a["carry"],a["older"]
    initial=breakdown["all"]["comparison"]["older"]["combined"]
    online=breakdown["later"]["comparison"]
    checks=dict(acquired_more_pairs=initial["omitted"]>0,acquired_more_triples=initial["gained"][2]>initial["lost"][2],
                openings=new["combined"][1]>=old["combined"][1],
                turns=new["measured"][3]<=1.05*old["measured"][3],
                jerk=new["measured"][2]<=1.05*old["measured"][2],
                travel=new["coast"]<=1.05*old["coast"])
    for key in ("frozen","reset","reverse"):
        c=online[key]["combined"]
        checks["online_vs_"+key]=c["omitted"]>0 and c["gained"][2]>c["lost"][2]
    epoch=[]
    for j in range(8 if label=="proxy-same" else 6):
        epoch.append({k:base.grade([r for r in v if r["j"]==j])["combined"] for k,v in groups.items()})
    print(label,count,{k:v["combined"] for k,v in a.items()},checks,flush=True)
    return dict(reads=count,checks=checks,windows=breakdown,by_offer=epoch,
                motion={k:axes(v) for k,v in groups.items()},cpu=data["cpu"])


def main():
    t=process_time()
    panels={k:evaluate(k) for k in session.PANELS}
    pins=delivery.pins({EARLIER,Path(__file__),Path(session.__file__),Path(audit.__file__),Path(base.__file__),
                        Path(base.score.__file__),Path(prior.__file__),Path(prior.timing.__file__),
                        *(ROOT/(k+".json.gz") for k in panels),*session.FILES.values()})
    training={k:float(np.load(ROOT/(k+".npz"))["cpu"]) for k in ("carry","frozen")}
    elapsed=sum(training.values())+sum(d["cpu"] for d in panels.values())+process_time()-t
    print("Recorded CPU seconds",elapsed,flush=True)
    with (ROOT/"summary.json").open("x") as out:
        json.dump(dict(panels=panels,pins=pins,practice_cpu=training,cpu=elapsed),out,
                  separators=(",",":"),allow_nan=False)
        out.write("\n")


if __name__=="__main__":
    main()
