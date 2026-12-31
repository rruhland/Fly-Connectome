"""Independent reissue of public updates and within-path prediction checks."""
from pathlib import Path
from time import process_time
import json
import numpy as np

from . import face_lesson96_panel as app
from .face_lesson96_panel import ROOT,NAMES,ROLES,screen,train,motor,previous,trial,delivery,play

OUT=ROOT/"summary.json"


class Predictions:
    def __init__(self,learned,weights):
        self.learned=learned
        self.versions=[learned,*[motor.Skill(weights,mode).start() for mode in ("reset","frozen")]]

    def read(self,*args):
        return [s.read(*args) for s in self.versions][0]


def reissue(name,groups):
    t=0
    w=screen.load()[0]
    params=app.fast.app.weights()[1]
    forecast=[]
    for role,rows in groups.items():
        assert [(r["i"],r["j"]) for r in rows]==list(np.ndindex((8,8)))
        for r in rows:
            if r["j"]==0:
                a=app.Skill(w,role)
            assert (r["before"],r["trace"])==a.save()
            actor=a.session(params)
            original=actor.drive
            if role=="carry":
                actor.drive=Predictions(original,w)
            with trial.exchange(trial.SETS[name][1]):
                reading,u=trial.audit.audit.audit.reissue(r["log"],actor)
            assert u==r["command"] and original.errors==r["error"]
            assert json.loads(json.dumps(play.live.records.bank.pack(reading)))==r["reading"]
            if role=="carry":
                residual=np.array([v.errors for v in actor.drive.versions]).T
                forecast.extend([[r["j"],*error] for error in residual])
            a.receive(reading)
            assert (r["after"],r["retained"])==a.save()
            t+=len(u)
            for k,h in (("combined",.045),("combined50",.050),("small",.025)):
                assert play.lift.streak(r["hits"][:len(r["clearance"])],r["clearance"],h)==r[k]
            assert np.max(abs(np.array(u)))<=34
            ref=np.array([[0]*5,*u[:r["end"]]])
            v=np.diff(ref,axis=0,prepend=ref[:1])
            assert np.max(abs(v))<=8
            assert np.max(abs(np.diff(v,axis=0)),initial=0)<=4
    samples=np.array(forecast)
    def score(x):
        return dict(n=len(x),mae_mmps=(np.abs(x[:,1:]).mean(axis=0)*200.).tolist())
    return t,dict(all=score(samples),first=score(samples[samples[:,0]==0]),
                  later=score(samples[samples[:,0]!=0]))


def run():
    t=process_time()
    initial=json.loads(screen.OUT.read_bytes())
    assert delivery.pins(map(Path,initial["pins"]))==initial["pins"]
    cost=initial["fit"]+initial["cpu"]+json.loads(train.CHECK.read_bytes())["cpu"]
    files={Path(__file__),Path(app.__file__),Path(trial.audit.__file__),
           Path(trial.audit.audit.__file__),Path(trial.audit.audit.audit.__file__),
           Path(trial.audit.audit.base.__file__),*app.fileset()}
    panels={}
    for name in NAMES:
        f=ROOT/f"{name}.json.gz"
        data=delivery.read(f)
        assert data["name"]==name and delivery.pins(map(Path,data["pins"]))==data["pins"]
        files.add(f)
        files.update(map(Path,data["pins"]))
        cost+=data["cpu"]
        groups=data["groups"]
        count,e=reissue(name,groups)
        d={}
        for k,keep in (("all",lambda j:True),("first",lambda j:j==0),("later",lambda j:j>0)):
            inputs={r:[v for v in rows if keep(v["j"])] for r,rows in groups.items()}
            stats={r:trial.audit.audit.stats(rows) for r,rows in inputs.items()}
            contrasts={r:trial.audit.compare(inputs["carry"],rows) for r,rows in inputs.items() if r!="carry"}
            d[k]=dict(stats=stats,contrasts=contrasts)
        panels[name]=dict(**d,reads=count,forecast=e)
        print(name,count,e,{k:r["combined"] for k,r in d["all"]["stats"].items()},flush=True)
    cost+=process_time()-t
    print("cost",cost)
    with OUT.open("x") as f:
        json.dump(dict(panels=panels,cpu=cost,pins=delivery.pins(files)),
                   f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    run()
