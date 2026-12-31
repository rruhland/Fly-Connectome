"""Reproduce the causal decisions and all learning before costing motion."""
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import predictive_hand116_panel as app, reversal111_score as audit
from .predictive_hand116_panel import ROOT,delivery,screen,images,fast,ROLES

OUT=ROOT/"summary.json"


def verify(data,files,w,params,render=False):
    groups=data["groups"]
    rooms=data["rooms"]
    assert rooms==(list(images.ROOMS) if render else list(range(8)))
    assert tuple(groups)==(("carry","frozen","reset","prior") if render else ROLES)
    def make(key,w,unused,params):
        return app.Skill(w,key)
    with patch.object(images,"make",make):
        reads=audit.redo(groups,w,None,params,rooms)
    old=audit.base.read(app.BASE,files)["groups"]["fixed"]
    for r in groups["prior"]:
        i,j=r["i"],r["j"]
        if render:
            if j==0:
                old=audit.base.read(app.app.ROOT/f"mjpg-{i}.json.gz",files)["groups"]["fixed"]
            earlier=old[j]
        else:
            earlier=old[i*8+j]
        for key in ("log","command","turn","hits","combined","issued","measured"):
            assert earlier[key]==r[key],key
    for r,z in zip(groups["reset"],groups["carry"],strict=True):
        if not z["j"]:
            assert r["command"]==z["command"]
    out=audit.detail(groups,{},reads)
    for key,rows in groups.items():
        err={}
        for name,part in (("first",rows[::8]),("later",[r for r in rows if r["j"]]),("all",rows)):
            x=np.array([v for r in part for v in r["error"]])
            err[name]=dict(n=len(x),mae=float(abs(x).mean()) if x.size else None,
                           affected=sum(r["command"]!=z["command"] for r,z in
                               zip(rows,groups["carry"],strict=True) if (name=="all" or (name=="first")== (r["j"]==0))))
        out["stats"][key]["forecast"]=err
    return out


def score():
    start=process_time()
    w,cpu=screen.load()
    files=app.fileset()|{Path(app.__file__),Path(audit.__file__),Path(__file__),
         Path(audit.base.__file__),Path(audit.base.check.__file__),Path(audit.base.audit.__file__)}
    params=app.app.fast.base.app.weights()[1]
    d=json.loads(screen.train.CHECK.read_bytes())
    assert d["pins"]==delivery.pins(map(Path,d["pins"]))
    assert not any(v["mismatch"] for v in d["data"].values())
    x=json.loads(screen.OUT.read_bytes())
    assert x["pins"]==delivery.pins(map(Path,x["pins"]))
    files.update({screen.OUT,screen.TAPE})
    cpu+=d["cpu"]+x["cpu"]
    desk=audit.base.read(app.OUT,files)
    cpu+=desk["cpu"]
    result={"higher":verify(desk,files,w,params)}
    if app.benefit(desk["groups"]):
        y=audit.base.read(ROOT/"render.json.gz",files)
        result["render"]=verify(y,files,w,params,True)
        cpu+=y["cpu"]
    cpu+=process_time()-start
    out=dict(**result,pins=delivery.pins(files),checks=d["data"],cpu=cpu,
             acquisition=x["results"]["all"])
    with OUT.open("x") as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write("\n")
    print("cpu",cpu,flush=True)


if __name__=="__main__":
    score()
