"""Reissue all teacher and delayed targets through the original dense court."""
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import impact_window99 as t
from .impact_window99 import trial,play,delivery,c,ROOT,previous

OUT=ROOT/"summary.json"
KEYS=("prior","teacher","later","longer")


def delayed(u,end):
    out=np.zeros_like(u)
    if end:
        out[1:end]=u[:end-1]
        out[end:]=out[end-1]
    return out


def validate(u,start,end,limit):
    if u.shape!=(60,5) or np.any(u[:,[0,4]]) or np.any(u[:start]) or not np.isfinite(u).all():
        raise ValueError("wrong motion or early move")
    if np.any(u!=np.rint(u)) or (end and np.any(u[end:]!=u[end-1])):
        raise ValueError("fractional or late movement")
    v=np.diff(u,axis=0,prepend=np.zeros((1,5)))
    a=np.diff(v,axis=0,prepend=np.zeros((1,5)))
    if np.max(abs(u))>34 or np.max(abs(v))>8 or (end and np.max(abs(a[:end]))>limit):
        raise ValueError("over budget")
    return int(np.max(abs(a[end]))) if end and end<len(u) else 0


def verify(x,k,cfg,u,start,end,limit):
    release=validate(u,start,end,limit)
    active=(np.arange(60)>=start)&(np.arange(60)<end)
    source=t.origin(x,k,cfg,0)
    dense=source.advance(u[None],dense=True)
    r=trial.grade(source,t.origin(x,k,cfg,0),dense,u[None],active[None])
    assert (r["start"],r["end"])==(start,end)
    hits=c.contacts(dense[0,:end])
    return dict(count=[r[f] for f in ("combined","combined50","small")],
                hit=hits.tolist(),rise=[z[1] for z in r["clearance"]],coast=r["coast"],
                issued=r["issued"],measured=r["measured"],release=release)


def check(row,label):
    assert row["count"]==list(map(int,label[1:4]))
    assert len(row["hit"])==int(label[4])
    for j,idx in enumerate((5,9,13),1):
        if j>=len(row["hit"]):
            break
        np.testing.assert_allclose(row["hit"][j][0],label[idx],atol=1e-12)
        np.testing.assert_allclose(row["rise"][j],label[idx+1],atol=1e-12)


def grade(rows,limit):
    n=len(rows)
    out={}
    for key in KEYS:
        a=[r[key] for r in rows]
        y=np.array([r["count"] for r in a])
        groups=[[int((z>=k).sum()) for k in (1,2,3,4)] for z in y.T]
        prior=np.array([r["prior"]["count"][0] for r in rows])
        p=np.array([r["teacher"]["count"][0] for r in rows])>=2
        keep=(y[:,0]>=2)&p
        out[key]=dict(n=n,counts=groups,gained_open=int(((y[:,0]>0)&(prior==0)).sum()),
            lost_open=int(((y[:,0]==0)&(prior>0)).sum()),pairs_held=int(keep.sum()),
            expiry_off=int(sum(r["release"]>limit for r in a)),
            **{k:np.mean([r[k] for r in a],axis=0).tolist() for k in ("measured","issued","coast")})
    return out


def run(mode,files):
    fit=ROOT/f"{mode}.json.gz"
    study=delivery.read(fit)
    assert delivery.pins(map(Path,study["pins"]))==study["pins"]
    files.update(map(Path,study["pins"]))
    files.add(fit)
    name,limit=t.MODES[mode]
    data=delivery.read(previous.ROOT/f"{name}-0.json.gz")
    rows=[]
    for i in range(8):
        p,k,_,cfg=previous.source(name,i)
        for j,x in enumerate(p):
            n=8*i+j
            r=data["groups"]["neutral"][n]
            d=study["data"][n]
            u=np.asarray(r["command"])
            assert r["active"]==(d is not None)
            a,b=r["start"],r["end"]
            v=u if d is None else np.asarray(d["command"])
            g=dict(i=i,j=j,start=a,end=b)
            for key,h in zip(KEYS,(u,v,delayed(v,b),v),strict=True):
                settings=dict(cfg,delay=cfg["delay"]+.005) if key=="longer" else cfg
                g[key]=verify(x,k,settings,h,a,b,limit)
            if d is not None:
                check(g["prior"],d["base"])
                check(g["teacher"],d["best"])
            assert g["prior"]["count"]==[r[k] for k in ("combined","combined50","small")]
            np.testing.assert_allclose(g["prior"]["measured"],r["measured"])
            rows.append(g)
    result={key:grade(v,limit) for key,v in (("all",rows),("const",rows[:32]),("variable",rows[32:]))}
    print(mode)
    for k,y in result.items():
        print(k,[(key,r["counts"][0],r["pairs_held"],r["expiry_off"]) for key,r in y.items()],flush=True)
    return dict(scores=result,rows=rows,train=study["cpu"])


def main():
    tick=process_time()
    files={Path(__file__),Path(play.lift.__file__),Path(trial.s.audit.__file__)}
    panels={mode:run(mode,files) for mode in t.MODES}
    cpu=sum(r["train"] for r in panels.values())+process_time()-tick
    with OUT.open("x") as f:
        json.dump(dict(panels=panels,cpu=cpu,pins=delivery.pins(files)),f,allow_nan=False,indent=1)
        f.write("\n")
    print(cpu)


if __name__=="__main__":
    main()
