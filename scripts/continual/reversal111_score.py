"""Reissue all proposals before comparing public cues with physical contacts."""
from pathlib import Path
from time import process_time
import json
import numpy as np
from . import reversal111_panel as app, reversal111_hand as hand, reversal111_images as images
from . import release_energy104_score as base, rebound_practice107_score as old
from .reversal111_panel import ROOT,H,play,trial,screen,delivery

OUT=ROOT/"summary.json"


def opportunity(rows):
    active=[r for r in rows if r["active"]]
    pre=[r for r in active if len(r["hits"])>1 and r["start"]/30<r["hits"][1][3]]
    leads=[r["hits"][1][3]-r["start"]/30 for r in pre]
    return dict(**base.stats(rows),
             started_before_contact=sum(1 for r in active if r["hits"] and r["start"]/30<r["hits"][0][3]),
             no_second=sum(len(r["hits"])<2 for r in active),
             before=len(pre),after=len(active)-len(pre)-sum(len(r["hits"])<2 for r in active),
             available_ms=(np.percentile(leads,[10,50,90])*1000.).tolist() if leads else [],
             contacts=[sum(len(r["clearance"])>=k for r in active) for k in range(1,6)],
             lens_updates=sum(r["trace"]!=r["retained"] for r in rows if "trace" in r),
             total=sum(r["combined"] for r in rows))


def split(rows):
    return dict(all=opportunity(rows),first=opportunity(rows[::8]),
                later=opportunity([r for r in rows if r["j"]]),
                constant=opportunity([r for r in rows if r["i"]<4]),
                variable=opportunity([r for r in rows if r["i"]>=4]))


def redo(groups,w,prior,params,rooms):
    reads=0
    with trial.exchange(trial.SETS["shared"][1]):
        for key,rows in groups.items():
            assert [(r["i"],r["j"]) for r in rows]==[(i,j) for i in rooms for j in range(8)]
            for r in rows:
                if r["j"]==0:
                    a=images.make(key,w,prior,params)
                assert [r["before"],r["trace"]]==list(a.save())
                actor=images.begin(key,a,params)
                reading,commands=base.audit.reissue(r["log"],actor)
                assert commands==r["command"]
                assert json.loads(json.dumps(play.live.records.bank.pack(reading)))==r["reading"]
                base.check.validate(np.array(commands),r["start"],r["end"],4)
                for k,h in (("combined",.045),("combined50",.05),("small",.025)):
                    assert play.lift.streak(r["hits"][:len(r["clearance"])],r["clearance"],h)==r[k]
                final=images.finish(key,a,actor,reading)
                for k,v in final.items():
                    assert r[k]==json.loads(json.dumps(v))
                if r.get("turn") is not None:
                    assert r["turn"][0]==r["log"][r["start"]][0]
                reads+=len(commands)
    return reads


def detail(groups,compares,n):
    contrasts={key:base.contrast(groups["carry"],rows) for key,rows in {**groups,**compares}.items()
               if key!="carry"}
    data={key:split(rows) for key,rows in groups.items()}
    print(n,[(k,d["all"]["combined"][:3],d["all"]["before"]) for k,d in data.items()],flush=True)
    return dict(reads=n,stats=data,contrast=contrasts)


def score():
    t=process_time()
    files,w,prior,params=images.materials()
    files.update({Path(__file__),Path(old.__file__),Path(base.__file__),Path(base.check.__file__),
              Path(base.audit.__file__),Path(hand.__file__)})
    cpu=0.
    panels={}
    for h in H:
        q=base.read(ROOT/f"height-{h}.json.gz",files)
        assert q["height"]==h
        groups=q["groups"]
        assert tuple(groups)==app.ROLES
        cpu+=q["cpu"]
        reads=redo(groups,w,prior,params,range(8))
        history={}
        for k,folder in (("upturn",app.earlier.ROOT),("descent",images.original.ROOT)):
            history[k]=base.read(folder/f"height-{h}.json.gz",files)["groups"]["carry"]
        panels[h]=detail(groups,history,reads)
        if h==160:
            subset=[r for r in groups["carry"] if r["i"] in images.ROOMS]
    data=base.read(hand.OUT,files)
    for r in data["rows"]:
        for key in ("plain","fixed"):
            assert list(hand.replay(r,w,params,key))==r[key]
    controls=hand.counts(data["rows"])
    assert json.loads(json.dumps(controls))==data["stats"]
    print(controls,flush=True)
    cpu+=data["cpu"]
    records={k:[] for k in images.ROLES}
    rooms={}
    for i in images.ROOMS:
        z=base.read(ROOT/f"mjpg-{i}.json.gz",files)
        assert z["i"]==i and tuple(z["groups"])==images.ROLES
        cpu+=z["cpu"]
        rooms[i]={k:opportunity(g) for k,g in z["groups"].items()}
        for key in records:
            records[key].extend(z["groups"][key])
    reads=redo(records,w,prior,params,images.ROOMS)
    rendered=detail(records,dict(projected=subset),reads)
    cpu+=process_time()-t
    print("cpu",cpu,flush=True)
    with OUT.open("x") as f:
        json.dump(dict(panels=panels,controls=controls,mjpg=rendered,by_room=rooms,
              projection=split(subset),pins=delivery.pins(files),cpu=cpu),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    score()
