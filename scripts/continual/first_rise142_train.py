"""Short projected practice and differentiation-free search at the original envelope."""
import ctypes as ct
from functools import lru_cache
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import first_rise142_relay as relay, first_rise142_drive as drive
from . import soft_stop131_train as lab, soft_stop131_check as audit
from .first_rise142_window import ROOT, delivery

HEAD = Path(drive.__file__).with_suffix(".hpp")
PLAN = ROOT/"PRACTICE.md"
CHECK = ROOT/"check.json"
FIT = ROOT/"acquired.npz"
PROFILE = lab.fast.OLD
W, OUT = drive.WIDTH, 28
SEED = 2142000
SCHEDULE = (128,256,384,512)


def inputs(files):
    files.update({Path(__file__),HEAD,Path(drive.__file__),PLAN,Path(audit.__file__),
                  Path(audit.old.__file__),Path(lab.__file__),Path(lab.slope.__file__),
                  lab.HEAD,Path(lab.motor.__file__),lab.PLAN,relay.SUMMARY})
    record = json.loads(relay.SUMMARY.read_bytes())
    assert record["pins"] == delivery.pins(map(Path,record["pins"]))
    files.update(map(Path,record["pins"]))
    assert all(r["-1.0"]["one"]>=16 for r in record["stats"].values())
    return np.r_[lab.fast.materials(files),np.zeros(W-48)]


def source():
    text = lab.body(PROFILE)
    for a,b in [
        ("namespace lab96 {",HEAD.read_text()+"\nnamespace lab96 {"),
        ("Drive brain{};","Drive brain{}; first142::History population{};"),
        ("if(v<-.52)down=noise[1];","""if(v<-.52)down=noise[1];
                    if(!locked && !expired && j>=noise[5] && .030<depth && depth<.304 &&
                       std::abs(width)<.085 && v<-.44 && v> -3.8 && v*dt<-.010)
                        active=locked=true;"""),
        ("change=brain.delta(w,learn", """double local[48];
            population.observe(eye.h,eye.v,eye.y,ref,rate,q,dq,w,local);
            change=brain.delta(local,learn"""),
        ("u=smooth131::evaluate(w+48,request,rate,ref,q,dq,j/30.-eye.stamp);","u=request;"),
        ("std::copy(extra,extra+9,out+15);","""std::copy(extra,extra+9,out+15);
    out[24]=score.speed[1]; out[25]=score.clearance[1];
    out[26]=score.radius[1]; out[27]=score.ordinal>=2 ? score.radius[2] : .076;"""),
        ("practice(rig,base,w+k*72", f"practice(rig,base,w+k*{W}"),
        ("out+dest*24", f"out+dest*{OUT}")]:
        text = lab.replace(text,a,b)
    return text


@lru_cache(maxsize=1)
def compiled():
    fn = lab.rig.blade.compile_source(source()).face96_trials
    v = lab.rig.blade.ARRAY
    fn.argtypes = [v,v,ct.c_int,v,v,v,v,ct.c_int,ct.c_int,ct.c_int,v,ct.c_void_p,ct.c_void_p]
    fn.restype = ct.c_int
    return fn


def run(d,w,mode="carry",trace=False):
    native = compiled()
    with patch.multiple(lab, native=lambda _:native, W=W, OUT=OUT, PROFILES={"old":PROFILE}):
        return lab.run(d,w,PROFILE,mode,trace)


def draw(seed,n=8,offers=4,test=False,gate=None):
    d = lab.draw(seed,n,offers,test)
    rng = np.random.default_rng([seed,142])
    # Column five was unused. It controls the separate activation gate alone.
    gate = rng.choice([0.,0.,0.,0.,3.,4.,lab.STEPS+1.],size=(n,offers)) if gate is None else np.full((n,offers),gate)
    d.lens[...,5] = gate[...,None]
    return d


def verify(d, weights, mode):
    s,u,m = run(d,weights,mode,True)
    np.testing.assert_array_equal(s,run(d,weights,mode))
    checks = 0
    for k,w in enumerate(weights):
        for i,room in enumerate(u[k]):
            actor = drive.Skill(w,mode)
            for j,rows in enumerate(room):
                assert not audit.old.motions(rows,m[k,i,j],actor,lab.base.prior())
                checks += int(rows[:,0].sum())
                audit.grade(d,i,j,rows,s[k,i,j],PROFILE)
                cmd = np.zeros((1,lab.STEPS,5))
                cmd[0,:,1:4] = rows[:,14:17]+rows[:,23:]
                world = lab.rig.Court(d.p[i,j],d.k[i],[0.]*3,**lab.base.config(d,i))
                dense = world.advance(cmd,dense=True)[0,:int(s[k,i,j,14])].reshape(-1,26)
                hits = audit.c.contacts(dense)
                heights = audit.play.lift.common_heights(dense,audit.c)
                first = [hits[0,0],heights[0][1],hits[0,2]] if len(hits) else [0.]*3
                expected = first+[hits[1,2] if len(hits)>1 else .076]
                np.testing.assert_allclose(expected,s[k,i,j,24:28],atol=1.e-10,rtol=0.)
    return checks


def check():
    t = process_time()
    files = set()
    original = inputs(files)
    d = draw(SEED-2,8,2,gate=lab.STEPS+1)
    a = run(d,original,"frozen",True)
    b = lab.fast.run(d,original[:48],"frozen",True,PROFILE)
    for x,y in zip((a[0][...,:15],*a[1:]),b,strict=True):
        np.testing.assert_array_equal(x,y)
    random = np.random.default_rng(SEED-3).normal(size=W)
    d = draw(SEED-4,8,2,gate=0.)
    counts = {m:verify(d,[original,random],m) for m in ("carry","reset","frozen")}
    doc = dict(steps=counts,pins=delivery.pins(files),cpu=process_time()-t)
    if CHECK.exists():
        old = json.loads(CHECK.read_bytes())
        old["cpu"] = doc["cpu"]
        assert old==doc
    else:
        CHECK.write_text(json.dumps(doc,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print("matched",counts,flush=True)


def baseline(files):
    w = inputs(files)
    x = json.loads(CHECK.read_bytes())
    assert x["pins"] == delivery.pins(files)
    files.add(CHECK)
    return w


def objective(x):
    n = x[...,1]
    base = .95*x[...,4]+1.8*n+.36*x[...,2]+.65*x[...,3]+1.8*(n>=2)+2.8*(n>=3)
    initial = (np.clip(x[...,24]/.14,-1.,1.2)+np.clip((x[...,25]-.065)/.068,-.6,1.))
    cost = .000043*x[...,15]+.33*x[...,15]/(90.+x[...,16])+.045*x[...,18]+.18*x[...,5]+.006*x[...,20]
    return (base+.64*initial-4.*x[...,27]-cost).mean((1,2))


def quality(r):
    return dict(count=[int((r[...,1]>=k).sum())for k in (1,2,3,4,8)],total=int(r[...,1].sum()),
                moving=int((r[...,24]>.05).sum()),speed=float(r[...,24].mean()),
                held=float(r[...,20].mean()))


def proceed(x):
    updated,old = map(quality,x[[0,-1]])
    return bool(all(updated["count"][j]>=.8*old["count"][j] for j in (0,1)) and
                (updated["moving"]>old["moving"] or updated["count"][1]>old["count"][1]))


def fit():
    t = process_time()
    files = set()
    old = baseline(files)
    pop = lab.bank.es.Population(old,np.random.default_rng(SEED-1),.76,20)
    history, options = [],[]
    for j in range(SCHEDULE[-1]):
        d = draw(SEED+j)
        pool = np.vstack([pop.proposals(),pop.mean,old])
        x = run(d,pool)
        value = objective(x)
        pop.update(value[:-2])
        history.append([value[-2],value[-1],pop.scale,*[float((y[...,24]>.05).sum())for y in x[-2:]],
                        *[float((y[...,1]>=k).sum()) for k in (1,2,3) for y in x[-2:]]])
        if (j+1)%32==0:
            print(j+1,round(process_time()-t,1),np.round(np.mean(history[-32:],0),2),flush=True)
        if j+1 in SCHEDULE:
            options.append(pop.mean.copy())
            validation = np.concatenate([run(draw(SEED+600+i,16,6,True,0.),np.stack([*options,old]))
                                         for i in range(12)],axis=1)
            print("validation", [quality(r) for r in validation],flush=True)
            if not proceed(validation):
                break
    selected = int(np.argmax(objective(validation)[:-1]))
    with FIT.open("xb") as f:
        np.savez_compressed(f,history=history,weights=options,old=old,validation=validation,selected=selected,
                            cpu=process_time()-t,pins=json.dumps(delivery.pins(files)))


def read(files):
    old = baseline(files)
    with np.load(FIT, allow_pickle=False) as f:
        assert json.loads(str(f["pins"])) == delivery.pins(files)
        files.add(FIT)
        np.testing.assert_array_equal(old,f["old"])
        data = f["validation"]
        assert len(f["history"])==(SCHEDULE[-1] if proceed(data) else SCHEDULE[0])
        k = int(np.argmax(objective(data)[:-1]))
        assert k==int(f["selected"])
        return (f["weights"][k],old),float(f["cpu"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    check()
    if not FIT.exists():
        fit()
    read(set())
