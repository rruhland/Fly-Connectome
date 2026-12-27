"""CL1914. Practice cross-evaluation and holdout on common versus separate choices."""
from pathlib import Path
import numpy as np
from . import phase_motor_fit as train
from . import velocity_memory as model, third_cycle_review as review, phase_motor_score as grade
from .third_cycle_review import study,pair,films,sessions

ROOT = Path("artifacts/cl1914_velocity_memory")
BANK = ROOT/"bank.json.gz"
RESULT = ROOT/"results.json.gz"
LAWS = ("constant","speed")


def actions(e,w):
    x = model.issue(e["control"],e["horizon"],e["revision"],w)
    return np.concatenate([e["control"][None],x])


def training(e,film,play,sim,w):
    x = actions(e,w)
    p, = e["p"]
    u,q = play(p,e,x,np.repeat(e["state"][None],len(x),axis=0))
    pair.common.validate(e,u)
    np.testing.assert_array_equal(u[0],e["rehearsal"])
    end = e["r"]["start"]+e["revision"]
    assert (u[:,:end]==u[0,:end]).all()
    motion = train.metrics(e,q,u,film)
    low,high = pair.common.grade(sim,e,u)
    value = quality(low,high,motion)
    return dict(low=low,high=high,motion=motion,value=value)


def quality(low,high,motion):
    m,b,s,j = motion
    def powers(n):
        return n+.85*(n>=1)+.25*(n>=2)
    reward = powers(low[6])+.55*powers(low.min(0))+.32*powers(high.min(0))
    return (reward-.055*m-.055*b-.25*j/j[0]-.3*np.maximum(0.,abs(s/s[0]-1.)-.05)
            -1.5*((low[6]==0)&(low[6,0]>0)))


def select(items):
    return {name:int(np.argmax(np.mean([r["value"] for r in items if name in ("both",r["law"])],axis=0)))
            for name in ("both",*LAWS)}


def practice():
    rows = pair.read(review.RESULT)["rows"]
    donors = [r for r in rows if r["i"]%6<4]
    w = np.array([model.fit(study.envelope,r["revision"]["best"]["w"]) for r in donors])
    assert w.shape==(32,model.K,3)
    files = [Path(__file__),ROOT/"PROTOCOL.md",Path(model.__file__),Path(review.__file__),
             Path(study.__file__),Path(study.envelope.__file__),review.RESULT]
    records = []
    with pair.runtime() as (play,sim):
        for k,i,film,e,ref in study.examples(files):
            if i%6>=4:
                continue
            study.verify(e,film,ref,play,sim)
            records.append(dict(law=k,i=i,**training(e,film,play,sim,w)))
    assert len(records)==32
    choice = select(records)
    sessions.base.write(BANK,dict(records=records,w=w,donors=[(r["law"],r["i"]) for r in donors],
                        choice=choice,pins=films.src.pins(files),cpu=pair.cpu()))
    print(choice,pair.cpu(),flush=True)


if __name__=="__main__":
    practice()
