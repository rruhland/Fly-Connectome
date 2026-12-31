"""CL2113. Learn a shared offset using paired, bounded offline movements."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np

from . import high_drive113_fit as prior
from .high_drive113_fit import ROOT,TRAIN,skill,match,checked,save
from .high_drive113_cases import fit,old

OUT = ROOT/"offset.json.gz"


def vectors():
    rng = np.random.default_rng(211300)
    vectors = np.zeros((48,11))
    vectors[:12,0] = .02*np.arange(1,13)
    vectors[:12,4] = -vectors[:12,0]
    v = vectors[12:]
    v[:,0] = rng.uniform(.05,.23,len(v))
    v[:,4] = -v[:,0]+rng.uniform(-.045,.045,len(v))
    v[:,1:3] = rng.uniform(-.05,.05,(len(v),2))
    v[:,3] = -v[:,1:3].sum(1)+rng.uniform(-.044,.026,len(v))
    v[:,5:10] = rng.uniform(-.003,.003,(len(v),5))
    v[:,10] = rng.uniform(-.6,.6,len(v))
    return np.vstack([np.zeros((1,11)),vectors,-vectors])


def practice(court,r,b):
    batch = np.stack([skill.motion.drive(z,r["ref"],r["tape"][0],r["limits"])
                      for z in skill.decode(r["f"],b)])
    s = fit.state(r)
    a = court.native
    cut = court.body.restore(s,a,court.hand,court.long)
    engine = court.job.fork.engine.native.advance
    with patch.object(engine,"LEAD",14):
        grade,_ = engine.extended(a,court.env[1],cut,bool(s["latch"]),batch)
    x,y = grade["landing"][:,:2].T
    a = grade["approach"]
    gap = a[:,1:4]-a[:,4:7]
    n = a[:,7:10]
    rim = np.linalg.norm(gap-np.sum(gap*n,axis=1,keepdims=True)*n,axis=1)
    legal = grade["legal"].astype(bool)
    margin = np.minimum(.7625-abs(x),np.minimum(y,1.37-y))
    score = np.clip(margin/.38,0.,1.)+np.clip(1.-rim/.076,0.,1.)
    return batch,legal,np.where(legal,score,0.)


def run():
    files = {Path(__file__),Path(prior.__file__), ROOT/"CALIBRATION.md"}
    rows = [r for r in checked(TRAIN,files)["rows"] if prior.feature(r) is not None]
    source = checked(prior.OUT,files)
    weights = np.array(source["weights"])
    v = vectors()
    held = np.array([r["base"]["win"] for r in rows])
    with match.native(files) as court:
        files.add(Path(court.job.fork.engine.native.advance.__file__))
        data = []
        for i,r in enumerate(rows):
            d = practice(court,r,prior.feature(r)@weights+v)
            ref = source["rows"][i]
            assert ref["index"]==r["index"] and ref["trials"][0]["grade"]["win"]==d[1][0]
            data.append(d)
            if (i+1)%5==0:
                print(i+1,round(process_time(),1),flush=True)
        tapes,legal,margin = (np.stack(x) for x in zip(*data, strict=True))
        lost = (held[:,None]&~legal).sum(0)
        order = np.lexsort((np.arange(len(v)),-margin.mean(0),lost,-legal.sum(0)))
        keep = np.unique(np.r_[0,order[:12]])
        checks = np.stack([np.stack([old.perturb(court,fit.state(r),t[keep],name)[:,1]
                    for name in old.SHIFTS[1:]],axis=1)
                    for r,t in zip(rows,tapes,strict=True)])
    grade = np.concatenate((legal[:,keep,None],checks),axis=2).transpose(1,0,2)
    best = fit.sort(grade,margin.T[keep],v[keep])[0]
    selected = keep[best]
    weights[0] += v[selected]
    print(keep,grade[:,:,0].sum(1),lost[keep],grade.all(2).sum(1),grade.sum((1,2)),
          selected,v[selected],round(process_time(),1))
    save(OUT,files,index=[r["index"] for r in rows], vectors=v.tolist(),held=held.tolist(),
        legal=legal.tolist(),margin=margin.tolist(),keep=keep.tolist(),grade=grade.tolist(),
        selected=int(selected),weights=weights.tolist())
    if lost[selected]==0:
        save(skill.MODEL,{OUT},weights=weights.tolist())


if __name__=="__main__":
    sys.setrecursionlimit(8200)
    run()
