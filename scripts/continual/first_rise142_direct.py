"""Intervention on the inherited motor, leaving sensory inputs unchanged."""
import ctypes as ct
from functools import lru_cache
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import first_rise142_train as train
from .first_rise142_train import lab, drive, W, ROOT, audit, PROFILE, OUT, delivery

PLAN = ROOT/"DIRECT.md"
FIT = ROOT/"direct.npz"
DIAGNOSTIC = ROOT/"random.json"
SEED = 2142700
SCHEDULE = (96,192,288,384)


@lru_cache(maxsize=1)
def compiled():
    text = lab.replace(train.source(),
        "T request=brain.issue(prior,change,eye.h,eye.v,eye.x,eye.dx,fresh,ref,rate,q,dq);",
        "T request{}; for(int k=0;k<3;k++)request[k]=limit(change[k],ref[k],rate[k]);")
    fn = lab.rig.blade.compile_source(text).face96_trials
    v = lab.rig.blade.ARRAY
    fn.argtypes = [v,v,ct.c_int,v,v,v,v,ct.c_int,ct.c_int,ct.c_int,v,ct.c_void_p,ct.c_void_p]
    fn.restype = ct.c_int
    return fn


def run(d,w,mode="carry",trace=False):
    native = compiled()
    with patch.multiple(lab,native=lambda _:native,W=W,OUT=OUT,PROFILES={"old":PROFILE}):
        return lab.run(d,w,PROFILE,mode,trace)


def verify(d,weights,mode):
    s,u,m = run(d,weights,mode,True)
    np.testing.assert_array_equal(s,run(d,weights,mode))
    checks = 0
    for k,w in enumerate(weights):
        for i,room in enumerate(u[k]):
            actor = drive.Skill(w,mode)
            for j,rows in enumerate(room):
                current = actor.start()
                for row in rows:
                    active,fresh,h,v,x,dx,y,t = row[:8]
                    if not active:
                        assert not row[23:].any()
                        continue
                    q,dq,ref,rate = row[8:20].reshape(4,3)
                    shift = current.read(h,v,y,t,fresh,ref,rate,q,dq)
                    np.testing.assert_allclose(shift,row[20:23],atol=2.e-12,rtol=0.)
                    step = lab.fast.projection(shift,ref,rate,PROFILE)
                    np.testing.assert_array_equal(step,row[23:])
                    checks += 1
                np.testing.assert_allclose(actor.save(),m[k,i,j],atol=2.e-12,rtol=0.)
                audit.grade(d,i,j,rows,s[k,i,j],PROFILE)
    return checks


def inputs(files):
    original = train.baseline(files)
    files.update({PLAN,Path(__file__)})
    return original


def pilot():
    t = process_time()
    files = set()
    old = inputs(files)
    draw = train.draw(train.SEED-5,16,4,True,0.)
    variants = np.random.default_rng(2142).normal(0.,1.,(16,W))
    checks = verify(train.draw(SEED-2,8,2,gate=0.),[variants[0]],"carry")
    x = np.vstack([old,variants])
    direct,inherited = [f(draw,x) for f in (run,train.run)]
    assert inherited[...,24].max()<=0.
    doc = dict(checks=checks,prior=[train.quality(r) for r in inherited],
               direct=[train.quality(r) for r in direct],pins=delivery.pins(files),cpu=process_time()-t)
    print("upward in probe", [int((a[...,24]>.05).sum()) for a in (inherited,direct)],flush=True)
    if DIAGNOSTIC.exists():
        last = json.loads(DIAGNOSTIC.read_bytes())
        last["cpu"]=doc["cpu"]
        assert last==doc
    else:
        DIAGNOSTIC.write_text(json.dumps(doc,sort_keys=True,indent=2,allow_nan=False)+"\n")


def objective(x):
    n = x[...,1]
    first = np.clip(x[...,24]/.090,-1.,1.25)
    return train.objective(x)+(.92*first+.32*(first>.55)+
                    .25*np.clip((x[...,25]-.065)/.070,-.6,1.)+.22*(n>=1)).mean((1,2))


def proceed(x):
    pilot = x[0]
    return bool((pilot[...,24]>.05).mean()>=.05 and (pilot[...,1]>=1).mean()>=.2)


def fit():
    t = process_time()
    files = set()
    inputs(files)
    files.add(DIAGNOSTIC)
    pop = lab.bank.es.Population(np.zeros(W),np.random.default_rng(SEED-1),.83,20)
    history,options = [],[]
    for j in range(SCHEDULE[-1]):
        pool = np.vstack([pop.proposals(),pop.mean])
        x = run(train.draw(SEED+j),pool)
        value = objective(x)
        pop.update(value[:-1])
        history.append([value[-1],pop.scale,float((x[-1,...,24]>.05).sum()),
                        *[float((x[-1,...,1]>=k).sum()) for k in (1,2,3)]])
        if (j+1)%32==0:
            print(j+1,round(process_time()-t,1),np.round(np.mean(history[-32:],0),2),flush=True)
        if j+1 in SCHEDULE:
            options.append(pop.mean.copy())
            validation = np.concatenate([run(train.draw(SEED+400+i,16,6,True,0.),np.stack(options))
                                         for i in range(12)],axis=1)
            print("validation", [train.quality(r) for r in validation],flush=True)
            if not proceed(validation):
                break
    selected = int(np.argmax(objective(validation)))
    with FIT.open("xb") as f:
        np.savez_compressed(f,history=history,weights=options,validation=validation,selected=selected,
                            cpu=process_time()-t,pins=json.dumps(delivery.pins(files)))


def read(files):
    inputs(files)
    files.add(DIAGNOSTIC)
    with np.load(FIT,allow_pickle=False) as f:
        assert json.loads(str(f["pins"])) == delivery.pins(files)
        files.add(FIT)
        data = f["validation"]
        assert len(f["history"])==(SCHEDULE[-1] if proceed(data) else SCHEDULE[0])
        k = int(np.argmax(objective(data)))
        assert k==int(f["selected"])
        return f["weights"][k],float(f["cpu"])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    pilot()
    if not FIT.exists():
        fit()
    read(set())
