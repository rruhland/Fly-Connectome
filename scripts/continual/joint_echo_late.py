"""CL1922. Learn a late trigger from the apparent outgoing speed."""
from pathlib import Path

import numpy as np

from . import joint_echo_score as screen, joint_echo_diagnostic as diag
from .joint_echo_diagnostic import actor,train,pair,sessions,films,fit,study,ref,RESULT,ROOT

OUT = ROOT/"late.json.gz"


def cue(frames):
    for j,r in enumerate(frames):
        effect = r["effect"]
        if effect["n"]>=2:
            label = effect.get("label")
            v = label and label.get("outgoing")
            return (j,float(v)) if v is not None and np.isfinite(v) else (None,None)
    return None,None


def score(item,play,sim,w,baseline):
    law,i,film,e = item
    t,v = cue(e["frames"])
    p, = e["p"]
    erased = w.copy()
    erased[:,-8:] = 0.
    x = actor.control(e["mixed"],e["horizon"],np.vstack((w,erased)))
    x[:,:t] = e["mixed"][:t]
    x = np.concatenate([e["mixed"][None],x])
    u,q = play(p,e,x,np.repeat(e["state"][None],len(x),0))
    pair.common.validate(e,u)
    assert (u[:,:e["r"]["start"]+t if t is not None else None]==
            u[0,:e["r"]["start"]+t if t is not None else None]).all()
    np.testing.assert_array_equal(u[0,:,1:4],baseline["pitch"])
    observed = e["frames"][t]["i"] if t is not None else None
    assert observed is None or observed==e["r"]["start"]+t+1
    h = sim(p,u,e["setup"])
    changes = [np.flatnonzero(np.any(u[j]!=u[0],axis=1)) for j in range(len(x))]
    first = [int(c[0]+1) if len(c) else None for c in changes]
    # A control read can offer a new pitch write only before the stop and the contact.
    times = np.where(h[:,2:5,3]>0,30*h[:,2:5,3],-1.)
    if observed is not None:
        until = times-observed
        timeslots = np.arange(observed,e["stop"]+1)
        usable = np.sum(timeslots[None,None,:]<times[:,:,None]-1.e-8,axis=2)
    else:
        until,usable = None,None
    low,high = pair.common.grade(sim,e,u)
    np.testing.assert_array_equal(low[:,0],baseline["shifts"])
    a,b,s,j = train.metrics(e,q,u,film)
    rapid = np.maximum(a-a[0],0)+np.maximum(b-b[0],0)
    cost = rapid+2*np.maximum(0,j/j[0]-1)+4*np.maximum(0,abs(s/s[0]-1)-.05)
    n,floor = low[6],low.min(0)
    value = n+.5*floor+2.*(floor>=4)-2.*np.maximum(0,n[0]-n)-.08*rapid-.04*cost
    return dict(seed=film["seed"],panel=law,i=i,t=t,v=v,observed=observed,first=first,
                times=times,until=until,usable=usable,deadline=e["deadline"],n=n,floor=floor,high=high[6],strong=high.min(0),
                m=a,u=b,speed=s,jerk=j,value=value,changed=(u!=u[:1]).any((1,2)))


def choose(rows,j,direction=0,threshold=0.,opposite=False):
    return [j if r["v"] is not None and ((direction*(r["v"]-threshold)>=0)!=opposite)
            else 0 for r in rows]


def utility(rows,idx):
    return sum(r["value"][j] for r,j in zip(rows,idx,strict=True))


def select(rows):
    cases = [(0,0,0.)]+[(j,d,k/20.) for j in range(1,17) for d in (1,-1) for k in range(17,28)]
    return max(cases,key=lambda p:utility(rows,choose(rows,*p)))


def main():
    files = [*study.files(),Path(__file__),Path(diag.__file__),Path(ref.__file__),diag.OUT,
             ROOT/"LATE.md",RESULT]
    bank = pair.read(diag.OUT)["rows"][:16]
    w = np.array([r["live"]["w"] for r in bank])
    base = pair.read(RESULT)["rows"]
    with study.runtime() as (play,sim):
        items = list(fit.examples(files,play,sim))
        later = [t for t in items if t[1]%6>=4]
        groups = {"practice":[t for t in items if t[1]%6<4],"later":later,"transfer":ref.transfer(files)}
        data = {}
        for name,group in groups.items():
            rows = []
            for item,r in zip(group,base[name],strict=True):
                assert (item[0],item[2]["seed"])==(r["panel"],r["seed"])
                rows.append(score(item,play,sim,w,r["base"]))
            if name=="practice":
                chosen = select(rows)
                always = max(range(17),key=lambda j:utility(rows,choose(rows,j)))
                print(chosen,always)
            j,d,k = chosen
            roles = dict(base=choose(rows,0),learned=choose(rows,j,d,k),opposite=choose(rows,j,d,k,True),
                         erase=choose(rows,j+16 if j else 0,d,k),always=choose(rows,always),
                         force=choose(rows,j))
            stats = {}
            for role,idx in roles.items():
                rec = {key:sum(r[key][v] for r,v in zip(rows,idx,strict=True))
                       for key in ("n","floor","high","strong","m","u","changed")}
                rec.update(robust=sum(r["floor"][v]>=4 for r,v in zip(rows,idx,strict=True)))
                stats[role] = rec
                print(name,role,rec)
            data[name] = dict(rows=rows,indices=roles,stats=stats)
    sessions.base.write(OUT,dict(chosen=chosen,always=always,data=data,pins=films.src.pins(files),cpu=pair.cpu()))


if __name__=="__main__":
    main()
