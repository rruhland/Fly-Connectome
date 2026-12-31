"""Use demonstrated wins, losses and departure sensitivity to assign the reuse regions."""
from dataclasses import asdict
from pathlib import Path
from time import process_time
import numpy as np
from . import crosscourt118_cases as archive,crosscourt118 as player
from .crosscourt118_cases import read,write,TRAIN,ROOT,live,CHOICES

PLAN=ROOT/"REUSE.md"


def values(row,limits):
    a=row["options"]["later"]
    x=a["info"][0]
    q,ref=a["read"][4]
    drift=x["address"][2]+live.motor.K/60.-row["public"]["f"][2]
    return [q[2]-ref[2],abs(drift),x["cost"]<=limits[int(a["front"])]]


def result(rows,take):
    before=[s["options"]["archive"] for s in rows]
    chosen=[s["options"]["later"] if new else old
                    for s,new,old in zip(rows,take,before,strict=True)]
    def count(k):
        y=np.array([r[k] for r in chosen],int)
        x=np.array([r[k] for r in before],int)
        v=y-x
        return dict(n=len(x),before=int(sum(x)),new=int(sum(y)),gain=int(sum(v>0)),
                    loss=int(sum(v<0)),net=int(sum(v)))
    return {k:count(k) for k in ("won","stable","hit")}|dict(used=int(sum(take)))


def apply(x,rule):
    return np.logical_and(x[:,2], ((x[:,0]>=rule.lag)&rule.read)|
                          ((x[:,1]>live.motor.K/60.)&rule.timing))


def acquire(rows,x):
    lag=float(np.quantile(x[:,0],.75))
    observed=[x[:,0]>=lag,x[:,1]>live.motor.K/60.]
    counts=[result(rows,np.logical_and(test,x[:,2])) for test in observed]
    def learn(r):
        return bool(r["won"]["gain"]>=2 and not r["won"]["loss"] and r["stable"]["net"]>=0)
    return player.Choice(lag,*map(learn,counts)),counts


def fit():
    files={PLAN,Path(__file__),Path(archive.__file__),Path(player.__file__)}
    start=process_time()
    data=read(TRAIN,files)
    rows=data["rows"]
    skill=live.load(files)
    x=np.array([values(r,skill.limits) for r in rows])
    rule,counts=acquire(rows,x)
    group=np.array([r["index"][0] for r in rows])
    used=np.zeros(len(x),bool)
    folds=[]
    for name in sorted(set(group)):
        test=group==name
        fit=[r for r,flag in zip(rows,test,strict=True) if not flag]
        spec,_=acquire(fit,x[~test])
        used[test]=apply(x[test],spec)
        folds.append(dict(omit=name,policy=asdict(spec)))
    summary=dict(policy=asdict(rule),effects=counts,folds=folds,withheld=result(rows,used),
           earlier=result(rows,apply(x,rule)),initial=result(rows,x[:,2]>0.),
           all={k:[sum(r["options"][k][h] for r in rows) for h in ("won","stable","hit")]
               for k in CHOICES})
    write(player.PATH,files,**summary,cpu=process_time()-start)
    print(summary["policy"],summary["earlier"],summary["withheld"],flush=True)


if __name__=="__main__":
    fit()
