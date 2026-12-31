"""Full decision and grade replay with paired motion and late contact speed."""
from pathlib import Path
from time import process_time
import json
from unittest.mock import patch
import numpy as np
from . import impact_memory121_panel as parent
from .impact_memory121_panel import audit,ROOT,screen,delivery,public,COURTS

OUT=ROOT/"summary.json"


def material(rows):
    values=[]
    for seq in range(1,6):
        contacts=[r for r in rows if len(r["clearance"])>seq]
        before=[r for r in contacts if r["combined"]>=seq-1]
        def describe(rows):
            return dict(n=len(rows),speed=float(np.median([r["hits"][seq][0] for r in rows]))
                  if rows else None,up=sum(r["hits"][seq][0]>.05 for r in rows),
                  rise=float(np.median([r["clearance"][seq][1] for r in rows])) if rows else None)
        values.append(dict(all=describe(contacts),still_live=describe(before)))
    return values


def comparison(key,render,files,w,params):
    data=audit.base.read(parent.file(key,render),files)
    groups=data["groups"]
    roles,rooms=parent.setup(key,render)
    assert tuple(groups)==roles
    def make(key,w,_,params):
        return parent.Skill(w,key)
    with patch.object(audit.images,"make",make):
        reads=audit.redo(groups,w,None,params,rooms)
    historic=[]
    for i in rooms:
        archive=audit.base.read(parent.control(key,render,i),files)
        fixed=[r for r in archive["groups"]["fixed"] if r["i"]==i]
        historic.extend(r for r in archive["groups"]["carry"] if r["i"]==i)
        check=[r for r in groups["prior"] if r["i"]==i]
        for a,b in zip(fixed,check,strict=True):
            for name in ("log","command","hits","clearance","combined","measured","coast"):
                assert a[name]==b[name]
    for a,b in zip(groups["carry"],groups["reset"],strict=True):
        assert a["j"] or a["command"]==b["command"]
    d=audit.detail(groups,dict(dual=historic),reads)
    d.update(next_panel=parent.benefit(groups),dual=audit.split(historic))
    for name,g in groups.items():
        d["stats"][name]["contacts"]=material(g)
    return d,data["cpu"]


def score():
    t=process_time()
    w,cpu=screen.load()
    files=parent.fileset()|{Path(__file__),Path(parent.__file__),Path(audit.__file__),
                 Path(audit.base.__file__),Path(audit.base.check.__file__),Path(audit.base.audit.__file__)}
    params=public.fast.base.app.weights()[1]
    a=json.loads(screen.train.CHECK.read_bytes())
    assert a["pins"]==delivery.pins(map(Path,a["pins"]))
    assert all(not r["mismatch"] for r in a["data"].values())
    b=json.loads(screen.OUT.read_bytes())
    assert b["pins"]==delivery.pins(map(Path,b["pins"]))
    files.update({screen.OUT,screen.TAPE})
    cpu+=a["cpu"]+b["cpu"]
    panels={}
    for key in COURTS:
        d,cost=comparison(key,False,files,w,params)
        panels[key]=d
        cpu+=cost
        if d["next_panel"]:
            image,cost=comparison(key,True,files,w,params)
            panels[key+"-mjpg"]=image
            cpu+=cost
    cpu+=process_time()-t
    print("cpu",cpu,flush=True)
    with OUT.open("x") as f:
        json.dump(dict(panels=panels,checks=a["data"],acquisition=b["results"]["all"],
                   pins=delivery.pins(files),cpu=cpu),f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    score()
