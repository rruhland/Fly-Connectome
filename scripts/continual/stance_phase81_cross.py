"""Mechanical replay only, preserving both movement envelopes."""
from pathlib import Path
from time import process_time
import json

import numpy as np

from . import stance_phase81_transfer as study
from .stance_phase81_transfer import app,ROOT,delivery
from .stance_phase81_live import play

ROLES=("frozen","carry")
PLAN=ROOT/"CROSS.md"


def follow(tape,posture,end):
    requested=np.asarray(tape,dtype=float)
    out=np.zeros_like(requested)
    ref=np.zeros((len(requested),3))
    rate=np.zeros_like(ref)
    for j,want in enumerate(requested.transpose(1,0,2)):
        v=play.stance.rates.bound(want[:,1:4]-ref,ref,rate)
        v=play.stance.rates.bound(v,posture+ref,rate)
        enabled=end>j
        rate=np.where(enabled[:,None],v,0.)
        ref+=rate
        assert (abs(ref)<=34).all() and (abs(posture+ref)<=34).all()
        out[:,j,1:4]=ref
    return out


def crossing(rows):
    loss=np.flatnonzero(rows[:,play.c.LIVE]==0)
    if not len(loss):
        return None
    at=rows[loss[0]]
    n=at[play.c.NORMAL]
    offset=at[play.c.BALL]-at[play.c.FACE]
    return float(np.linalg.norm(offset-n*np.dot(offset,n)))


def simulate(p,kernel,tapes,settings,same):
    posture=np.array([r["stance"] for r in settings])
    tape=np.array([r["command"] for r in tapes])
    end=np.array([r["end"] for r in tapes])
    u=follow(tape,posture,end)
    if same:
        np.testing.assert_array_equal(tape,u)
    court=play.stance.Court(p,kernel,posture)
    dense=court.advance(u,dense=True)
    changed=(tape!=u).any(axis=2)
    data=[]
    for a,t,r,clipped in zip(dense,end,tapes,changed,strict=True):
        samples=a[:t]
        h=play.c.contacts(samples)
        clear=play.lift.common_heights(samples,play.c)
        powered=play.lift.streak(h,clear,.045)
        if same:
            assert powered==r["combined"] and clear==r["clearance"]
            assert play.c.contacts(a).tolist()==r["hits"]
        loss=crossing(samples.reshape(-1,26))
        data.append(dict(i=r["i"],j=r["j"],score=powered,hit_count=len(h),
                         changed=int(clipped.sum()),loss_radius=loss))
    return data


def summary(data):
    return dict(n=len(data),clipped=sum(bool(r["changed"]) for r in data),
                reached=[sum(r["score"]>=k for r in data) for k in (1,2,3,4,8)],
                next_after_opening=sum(r["score"]>0 and r["hit_count"]>=3 for r in data),
                edge_after_opening=sum(r["score"]==1 and r["hit_count"]==2 and
                    r["loss_radius"] is not None and r["loss_radius"]>.076 for r in data))


def run():
    t=process_time()
    sources={Path(__file__),PLAN,ROOT/"summary.json",*study.sources()}
    evidence={}
    totals={}
    for label in (*app.PANELS,"transfer"):
        src=ROOT/(label+".json.gz")
        sources.add(src)
        record=delivery.read(src)
        groups=app.unpack(record)
        setup=study.setup if label=="transfer" else app.setup
        pairs=evidence[label]={}
        for i in range(record["rooms"]):
            p,_,k=setup(label,i)
            match={role:[r for r in groups[role] if r["i"]==i] for role in ROLES}
            for posture in ROLES:
                for policy in ROLES:
                    rows=simulate(p,k,match[policy],match[posture],posture==policy)
                    pairs.setdefault(posture+"_with_"+policy,[]).extend(rows)
        totals[label]={k:summary(data) for k,data in pairs.items()}
        print(label,totals[label],process_time()-t,flush=True)
    delivery.store(ROOT/"cross.json.gz",dict(panels=evidence,summary=totals,pins=delivery.pins(sources),
                                             cpu=process_time()-t))


if __name__=="__main__":
    run()
