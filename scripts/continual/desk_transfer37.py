"""CL2037. Offline rendered drops on an arm fitted from public encoder evidence."""
from dataclasses import asdict, replace
from pathlib import Path
from time import process_time
import sys, inspect
from unittest.mock import patch

import numpy as np

from . import lateral_memory32_trial as prior, pitch_field_run as judge
from .lateral_memory32_trial import live, motor
from .pitch_field_run import delivery, cameras, c

ROOT=Path("artifacts/cl2037_desk_transfer")
PLAN=ROOT/"PROTOCOL.md"
SEED=203740
ROLES=("frozen","prior","drift")
N=12
M=5
IMAGES=live.replay.images


def sources():
    files=delivery.sources()-{delivery.fit.PLAN}
    files.update({Path(__file__),PLAN,c.CPP,c.CPP.with_name("fast_impact.cpp"),
        c.CPP.with_name("sliding_impact.inc"),delivery.fit.FIT,prior.ROOT/"inputs.sha256",
        Path(inspect.unwrap(prior.STEERING).__code__.co_filename),Path(__file__).with_name("desk_marks.py")})
    files.update(Path(v.__file__) for v in (prior,motor,judge,judge.score,IMAGES,
             IMAGES.dc,cameras,live.render,live.active.angle,live.replay.release_optics.fv,
             delivery.sim,c))
    return files


def body(i):
    if not 0<=i<N:
        raise ValueError(i)
    name=("same","early","late")[i//4]
    group=delivery.GROUPS[i%4]
    rng=np.random.default_rng(SEED+i)
    p=delivery.worlds.earlier.make(rng,group,M)
    p[:,106]=0.
    return name,group,p,np.asarray(delivery.read(delivery.fit.FIT)["kernels"][name])


def sensor(i,j,mode,grip=None):
    if mode not in ("proxy","mjpg") or not (0<=i<N and 0<=j<M):
        raise ValueError("Unknown camera study configuration")
    # Reuse CL2031 mounting assumptions. Give each drop its own phases even
    # when the mounting is restored. Match the exposure ages in both modes.
    seed=(SEED+i)*100+j
    with patch.object(judge,"STUDY",SEED):
        proto=judge.lenses(i,4 if j==2 else 0)
    a,b=proto._streams
    rig=a.rig
    pair=cameras.Cameras(seed,mode=mode,rig=rig,side=a.cfg,wrist=b.cfg)
    if grip is None:
        grip="oblique" if j==i%M else "drop"
    if mode=="mjpg":
        return IMAGES.Render(pair,seed,grip)
    return pair


def empty(pair,p,i,j):
    seed=(SEED+i)*100+j
    side=pair._streams[0]
    a=cameras._Stream(side.cfg,False,side.rig,"mjpg",6*seed)
    return IMAGES._Exposure(a.full,a.cfg,None,cameras.geometry(c.Court(p).start[0])).ready


def play(p,law,i,j,mode,params,state,offset):
    pair=sensor(i,j,mode)
    ready=empty(pair,p,i,j) if mode=="proxy" else None
    player=motor.Session(params,prior.STEERING(),state,offset,empty=ready)
    player.vision=live.replay.Optics("paired")
    view=live.Camera(pair,player)
    with patch.object(live.s,"c",delivery.Apparatus(law)):
        row,log,dense=live.s.run(p,player,view,details=True)
    row.pop("decision_ms")
    trace=motor.Trace()
    frames=[]
    for obs,req,receipt in log:
        trace.observe(obs,req,receipt)
        frames.append([obs.time,list(obs.q),obs.blade,[asdict(f) for f in obs.frames],
                       req.enabled,req.ended,req.reason,list(obs.ref)])
    reading=trace.reading()
    marks=trace.horizontal()
    signal=motor.evidence(marks,reading)
    row.update(tilt=float(player.orientation.tilt) if player.orientation.present else None,
               marks=marks,signal=signal,reading=live.records.bank.pack(reading),
               late=bool(row["active"] and row["hits"] and row["start"]/30.>=row["hits"][0][3]),
               log=frames,**prior.score(dense[0],row))
    judge.audit(p,law,row,dense)
    assert row["combined"]==row["both"] and row["combined50"]==row["both50"]
    live.replay.verify(row)
    return row,reading


def path(i,mode):
    return ROOT/f"{mode}-{i}.json.gz"


def study(i,mode):
    import cv2
    cv2.setNumThreads(1)
    files=sources()
    dest=path(i,mode)
    if dest.exists():
        assert delivery.read(dest)["pins"]==delivery.pins(files)
        return
    start=process_time()
    response,group,offers,law=body(i)
    learners={k:live.prior.player("curve") for k in ROLES}
    drift=motor.Memory(motor.CANDIDATES["drift"])
    indices={k:[] for k in ROLES}
    rows=[]
    for j,p in enumerate(offers):
        unique={}
        for k,learner in learners.items():
            w,state=learner.weights(),learner.estimate().values()
            offset=drift.adjustment(state) if k=="drift" else np.zeros(3)
            key=(w.tobytes(),state.tobytes(),tuple(offset))
            if key not in unique:
                row,reading=play(p,law,i,j,mode,w,state,offset)
                unique[key]=len(rows),reading
                rows.append(row)
            index,reading=unique[key]
            r=rows[index]
            before=learner.save()
            pre=drift.value if k=="drift" else 0.
            if k!="frozen":
                learner.update(reading)
            if k=="drift":
                drift.update(r["signal"])
            indices[k].append(dict(row=index,before=before,after=learner.save(),
                                   state=state.tolist(),offset=offset.tolist(),pre=pre,
                                   post=drift.value if k=="drift" else 0.))
        if j==0:
            assert len(unique)==1
    duration=process_time()-start
    delivery.store(dest,dict(i=i,mode=mode,rows=rows,histories=indices,response=response,
                            group=group,params=offers.tolist(),cpu=duration,pins=delivery.pins(files)))
    print(mode,i,group,response,len(rows),
        [sum(rows[m["row"]]["both"] for m in v) for v in indices.values()],round(duration,2),flush=True)


if __name__=="__main__":
    for index in map(int,sys.argv[2:]):
        study(index,sys.argv[1])
