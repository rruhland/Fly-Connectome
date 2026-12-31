"""Audit selection, public trajectory and active consecutive grade."""
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from . import lift_bank123_panel as app,lift_bank123_test as test,impact_memory121_score as old
from .lift_bank123_panel import ROOT,audit,delivery,screen,train,COURTS,lessons,panel

OUT=ROOT/"summary.json"


def read(p,files):
    data=json.loads(p.read_bytes())
    files.add(p)
    files.update(map(Path,data["pins"]))
    assert data["pins"]==delivery.pins(map(Path,data["pins"]))
    return data


def comparison(key,render,files,w,params):
    with patch.object(old,"parent",app),patch.object(audit.images,"finish",app.finish):
        detail,cpu=old.comparison(key,render,files,w,params)
    groups=delivery.read(app.file(key,render))["groups"]
    first=groups["carry"]
    for role,rows in groups.items():
        d=detail["stats"][role]
        d["choices"]=dict(zip(screen.NAMES,np.bincount([r["selected"] for r in rows
                 if r["selected"] is not None],minlength=6).tolist(),strict=True))
        d["changed"]=sum(a["command"]!=b["command"] for a,b in zip(rows,first,strict=True))
        d["swaps"]=sum(a["selected"]!=b["selected"] for a,b in zip(rows,first,strict=True))
        if role!="carry":
            assert all(r["trace"]==r["retained"] for r in rows)
    return detail,cpu


def score():
    t=process_time()
    files=app.fileset()|{Path(__file__),Path(app.__file__),Path(panel.__file__),Path(old.__file__),
              Path(test.__file__),Path(audit.__file__),Path(audit.base.__file__),
              Path(audit.base.check.__file__),Path(audit.base.audit.__file__)}
    practice=read(screen.PILOT,files)
    result=read(test.OUT,files)
    w=app.weights(files)
    params=panel.public.fast.base.app.weights()[1]
    with np.load(test.SCORES,allow_pickle=False) as store:
        a,b,c=(store[k] for k in ("x","z","choices"))
        assert test.stats(a,b,c)==result["results"]["all"]
        ii,jj=np.indices(a.shape[1:3])
        assert np.array_equal(a[:3],a[3:][c,ii,jj])
        assert np.array_equal(b[:3],b[3:][c,ii,jj])
        assert result["checks"]==test.criteria(result["results"]["all"])
    cpu=sum(z["fit"]+z["cpu"] for z in (practice,result))
    panels={}
    for name in COURTS:
        d,cost=comparison(name,False,files,w,params)
        panels[name]=d
        cpu+=cost
        if d["next_panel"]:
            p,cost=comparison(name,True,files,w,params)
            panels[name+"-mjpg"]=p
            cpu+=cost
    cpu+=process_time()-t
    with OUT.open("x") as f:
        json.dump(dict(panels=panels,pilot=practice["results"]["all"],
                 test=result["results"]["all"],checks=result["checks"],
                 cpu=cpu,pins=delivery.pins(files)),f,allow_nan=False,indent=2)
        f.write("\n")
    print("Total",cpu,flush=True)


if __name__=="__main__":
    score()
