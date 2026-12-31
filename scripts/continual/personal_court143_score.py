"""Compare the local WebAssembly trajectories to the native rollouts and physical replay."""
from contextlib import nullcontext
from . import personal_court143_precision as precise
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import process_time
from hashlib import sha256

import numpy as np
from . import personal_court143 as lab,power_practice130_train as earlier
from .personal_court143 import measured,fast,ROOT,ROLES,RANGE

OUT=ROOT/"summary.json"
JS=Path(__file__).with_name("personal_court143.js")
CHECK=JS.with_suffix(".cjs")
N=(0,10,18)


def browser(canonical):
    with TemporaryDirectory() as folder:
        subprocess.run(["node",str(CHECK),folder,"canonical" if canonical else "as-is"],check=True)
        here=Path(folder)
        web=json.loads((here/"browser.json").read_bytes())
        data=np.fromfile(here/"simulation.bin",dtype="<f8")
        return web,data.reshape(3,2,3,8,8,5502)


def forecast(d):
    prior=measured.start("table")
    held=measured.start("earlier")
    cold=measured.start("cold")
    history=[]
    errors=[]
    def check(n):
        snap=d["steps"][n]
        assert snap["valid"] and prior.updates==snap["count"]
        np.testing.assert_allclose(prior.delay,snap["delay"],atol=1.e-13,rtol=0.)
        np.testing.assert_allclose(np.ravel(prior.kernels()),snap["response"],atol=1.e-10,rtol=0.)
        history.append(np.asarray(prior.kernels()))
    check(0)
    for i,(p,r) in enumerate(zip(measured.records(),d["records"],strict=True)):
        pred=np.array([prior.measure(p,learn=True),held.measure(p,learn=False),cold.measure(p,learn=True)])
        np.testing.assert_allclose(r["predictions"],pred,atol=1.e-8,rtol=0.)
        e=abs(pred-np.asarray(p.positions)[1:])
        np.testing.assert_allclose(r["errors"],e,atol=1.e-8,rtol=0.)
        np.testing.assert_allclose(r["mae"],e.mean(axis=(1,2)),atol=1.e-8,rtol=0.)
        errors.append(e)
        check(i+1)
    def report(err):
        s=np.concatenate(err,axis=1)
        return dict(n=s.shape[1],mae=s.mean(axis=(1,2)).tolist(),max=s.max(axis=(1,2)).tolist())
    return history,dict(all=report(errors),first=report(errors[:10]),later=report(errors[10:]))


def parse(tapes):
    return (tapes[...,:15],tapes[...,15:25],tapes[...,25:2521].reshape(8,8,96,26),
            tapes[...,2521:5017].reshape(8,8,96,26),tapes[...,5017:5497].reshape(8,8,96,5),tapes[...,5497:])


def physics(d,i,j,score,tape,truth,events,hold):
    base=fast.base
    n=int(score[6])
    assert 0<=n<96 and not events[n:].any()
    assert np.all(np.diff(events[:n,0])>0.)
    for s,k in enumerate((.045,.025,.050),1):
        count=0
        for v in events[1:n]:
            if v[1]<=.05 or v[2]<k:
                break
            count+=1
        assert count==score[s]
    u=np.zeros((96+15,5))
    steps=tape[:,23:26]
    assert np.all(steps==steps.round()) and np.max(abs(steps))<=8
    u[:96,1:4]=np.cumsum(steps,axis=0)
    assert not u[:int(score[13])].any() and np.max(abs(u))<=34
    np.testing.assert_array_equal(u[:95,1:4],tape[1:,14:17])
    u[96:]=u[95]
    end=int(score[14])
    assert 0<end<=96 and not steps[end:].any()
    v=fast.rig.Court(d.p[i,j],d.k[i],[0.]*3,**base.config(d,i))
    all_samples=v.advance(u[None],dense=True)[0]
    np.testing.assert_array_equal(np.rint(all_samples[:95,-1,2:5]),tape[1:,8:11])
    body_error=float(np.max(abs(all_samples[:95,-1,:12]-truth[1:,:12])))
    ball_error=float(np.max(abs(all_samples[:95,-1,12:18]-truth[1:,12:18])))
    active=all_samples[:end]
    hits=earlier.c.contacts(active)
    heights=base.play.lift.common_heights(active,earlier.c)
    assert len(hits)==n
    for k,t in enumerate((.045,.025,.05),1):
        assert base.play.lift.streak(hits,heights,t)==score[k]
    coast=all_samples[end:end+15].reshape(-1,26)
    delta=np.diff(np.vstack((active[-1,-1,6:9],coast[:,6:9])),axis=0)
    a=(np.linalg.norm(delta,axis=1).sum()*1000.,abs(delta[:,2]).sum()*1000.,
          np.max(abs(coast[:,2:5])))
    np.testing.assert_allclose(a,hold[:3],atol=1.e-7,rtol=0.)
    return body_error,ball_error


def compare(a,b):
    s,m,u,*_=parse(a)
    t,n,v,*_=parse(b)
    return differences(s,m,u,t,n,v)


def differences(s,m,u,t,n,v):
    diff=u[...,23:]!=v[...,23:]
    return dict(grade=int(np.sum(s[...,1]!=t[...,1])),
             thresholds=int(np.sum((s[...,2:4]!=t[...,2:4]).any(axis=2))),
             contacts=int(np.sum(s[...,6]!=t[...,6])),
             duration=int(np.sum((s[...,13:15]!=t[...,13:15]).any(axis=2))),
             cue=int(np.sum((u[...,:2]!=v[...,:2]).any(axis=3))),
             increments=int(diff.sum()),joint_frames=int(diff.any(axis=3).sum()),
             offers=int(diff.any(axis=(2,3)).sum()),
             memory=float(np.max(abs(m-n))),
             observed=float(np.max(abs(u[...,2:8]-v[...,2:8]))))


def audit(d,tapes,w,role,strict):
    score,memory,read,truth,events,hold=parse(tapes)
    x,u,m=fast.run(d,w,role,True,fast.OLD)
    diff=differences(score,memory,read,x[0],m[0],u[0])
    if strict:
        np.testing.assert_allclose(score,x[0],atol=1.e-8,rtol=0.)
        np.testing.assert_allclose(read,u[0],atol=1.e-8,rtol=0.)
        np.testing.assert_array_equal(read[...,23:],u[0,...,23:])
        np.testing.assert_allclose(memory,m[0],atol=1.e-8,rtol=0.)
        assert not any(diff[k] for k in diff if k not in ("memory","observed"))
    errors=[]
    for i in range(8):
        for j in range(8):
            errors.append(physics(d,i,j,score[i,j],read[i,j],truth[i,j],events[i,j],hold[i,j]))
    move=score[...,13]<96
    return dict(vs_native=diff,count=[int(np.sum(score[...,1]>=k)) for k in (1,2,3,4,8)],
           raised=[int(np.sum(score[...,3]>=k)) for k in (1,2,3,4)],
           all=score[...,1].astype(int).tolist(),total=int(score[...,1].sum()),
           verified=int(read[...,0].size),active=int(read[...,0].sum()),
           updates=memory[:,-1,-1].astype(int).tolist(),
           working=int(move.sum()),stop_mm=np.percentile(hold[move][:,0],[50,90,100]).tolist(),
           max_errors=np.max(errors,axis=0).tolist())


def main():
    t=process_time()
    files={Path(__file__),Path(earlier.__file__),CHECK,JS,lab.BUILD,Path(earlier.c.__file__)}
    d=json.loads(lab.BUILD.read_bytes())
    assert d["source"]==sha256(lab.cpp().encode()).hexdigest()
    assert d["pins"]==fast.delivery.pins(map(Path,d["pins"]))
    files.update(map(Path,d["pins"]))
    p=json.loads(precise.REPORT.read_bytes())
    files.add(precise.REPORT)
    assert p["source"]==sha256(precise.align(lab.cpp()).encode()).hexdigest()
    assert p["pins"]==fast.delivery.pins(map(Path,p["pins"]))
    files.update(map(Path,p["pins"]))
    inputs=json.loads(lab.BUNDLE.read_bytes())
    panels={}
    node_sec=0.
    for strict in (False,True):
        web,tapes=browser(strict)
        node_sec+=web["cpu"]
        states,grade=forecast(web)
        print("Forecast",grade,flush=True)
        data={}
        info=np.zeros((8,30))
        info[:,2]=2
        draw=fast.base.Draw
        with precise.common() if strict else nullcontext():
            for a,n in enumerate(N):
                results={}
                # Use the measured browser output after checking each against the Python model.
                response=np.asarray(web["steps"][n]["response"]).reshape(3,3,11)
                for b,h in enumerate(RANGE):
                    v=draw(np.asarray(inputs["physical"][b]),np.tile(response,(8,1,1,1)),
                           info,np.asarray(inputs["lens"]))
                    panel={}
                    for r,role in enumerate(ROLES):
                        value=audit(v,tapes[a,b,r],np.array(inputs["drive"]),role,strict)
                        if strict:
                            value["from_original"]=compare(tapes[a,b,r],raw[a,b,r])
                        panel[role]=value
                        print(strict,n,h,role,value["count"],value["max_errors"],flush=True)
                    # First attempts on an installation have equal movement and readout.
                    for columns in (slice(0,15),slice(25,None)):
                        np.testing.assert_array_equal(tapes[a,b,0,:,0,columns],tapes[a,b,1,:,0,columns])
                    results[h]=panel
                data[n]=results
        if not strict:
            raw=tapes
        panels["sim" if strict else "original"]=data
    cpu=process_time()-t+node_sec+d["cpu"]+p["cpu"]
    lab.write(OUT,dict(**panels,forecast=grade,cpu=cpu,node=web["node"],
           node_sec=node_sec,pins=fast.delivery.pins(files)))


if __name__=="__main__":
    main()
