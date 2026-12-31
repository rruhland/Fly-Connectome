"""CL1991. Deliver decoded, delayed camera frames to unexcited direct learners."""
from dataclasses import asdict
from pathlib import Path
from hashlib import sha256
from time import process_time
import json
import gzip
import sys
import numpy as np

from . import drop_shadow as controller, support_arc_challenge as lab
from . import support_arc_feedback as adapter, rebound_error_panels as older, release_optics
from .support_arc_challenge import field,sim,audit

ROOT=Path("artifacts/cl1991_drop_shadow")
PLAN=ROOT/"PROTOCOL.md"
BASE=ROOT.parent/"cl1968_rebound_error/carry-196805.npz"
MODEL=ROOT.parent/"cl1981_speed_curve/curve-198103.npz"
ROLES=("curve","previous","broad","desk")
SEED=199101


def pins():
    files={PLAN,Path(__file__),BASE,MODEL,field.audit.MOTORS["broad"],field.audit.MOTORS["desk"],
           field.d.OLD,field.d.CURVES,field.c.CPP,field.c.CPP.with_name("fast_impact.cpp"),
           field.c.CPP.with_name("sliding_impact.inc")}
    files.update(Path(m.__file__) for m in (controller,controller.motor,controller.observation,
        controller.adaptive,controller.older,controller.motor.rates,controller.motor.field_vision,
        lab,adapter,older,older.earlier,release_optics,field,field.d,field.c,field.cam,field.audit,
        field.cam.optics,field.stream,sim,sim.observer,sim.render,audit))
    return {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files}


def start(role):
    if role in ("broad","desk"):
        w=np.load(field.audit.MOTORS[role])["weights"]
        return controller.Shadow(w,"arc",mode="fixed")
    if role not in ("curve","previous"):
        raise ValueError(role)
    data=np.load(MODEL if role=="curve" else BASE)
    w=data["prior"]
    np.testing.assert_array_equal(w,np.load(field.audit.MOTORS["broad"])["weights"])
    return controller.Shadow(w,"arc",data["gains" if role=="curve" else "weights"],role)


def room(index):
    if index not in range(12):
        raise ValueError(index)
    rng=np.random.default_rng(SEED+index)
    offers=older.draw(rng,"desk",3)
    direction=("ordinary","tilt","spin")[index%3]
    matched=.55 if index<6 else .695
    law="constant" if (index//3)%2==0 else "both"
    active=audit.law_at(law,matched)
    reach=index in (2,4,7,9)
    loss=index%4 in (1,2)
    result=[]
    for j,p in enumerate(offers):
        p=p.copy()
        if reach:
            p[1:4]=np.deg2rad([-10.,-30.,40.])
        p[109],p[142],p[143]=active
        angle=p[108]
        if direction=="tilt":
            angle=np.deg2rad(4.)
        if direction=="spin":
            p[138]-=25.
        q=field.c.stationary(p,p[115:118],p[118:121],p[138:141],tilt=angle)
        result.append(q)
    return dict(direction=direction,law=law,matched=matched,reach=reach,loss=loss),np.asarray(result)


def view(index,j,flags):
    # Hold mounting and settings, vary hand and image phase through the history.
    nominal=sim.pair(SEED,index,reach=flags["reach"],loss=flags["loss"])
    a,b=nominal._streams
    seed=100*SEED+3*index+j
    pair=field.cam.Cameras(seed,mode="mjpg",side=a.cfg,wrist=b.cfg,rig=a.rig)
    case=("drop","oblique","vertical")[(index+j)%3]
    return case,sim.View(pair,seed,case)


class Record:
    def __init__(self,watch):
        self.watch=watch
        self.rows=[]
        self.images=None

    def observe(self,obs):
        estimate=self.watch.read(obs.time,obs.blade,obs.frames,self.images)
        self.rows.append(estimate)
        self.images=None
        return estimate


class Replay:
    def __init__(self,rows):
        self.rows=iter(rows)

    def observe(self,obs):
        y=next(self.rows)
        assert y.time==obs.time
        return y


def replay(actor,events,visual):
    actor.begin()
    actor.session.vision=watch=Replay(visual)
    for obs,req,ack in events:
        assert req==actor.predict(obs)
        actor.accept(ack)
    assert next(watch.rows,None) is None
    return actor.finish()


def trial(index,j,flags,p,actor):
    case,cameras=view(index,j,flags)
    received=Record(actor.begin())
    actor.session.vision=received
    feed=lab.Delivery(cameras,received)
    row,events,dense=field.run(p,actor,feed,details=True)
    cpu_ms=row["decision_ms"]
    audit.measure(row,p,dense)
    old=actor.finish()
    row.update(case=case)
    return row,events,received.rows,old,cpu_ms


def dump(path,record):
    msg=json.dumps(record,allow_nan=False,separators=(",",":")).encode()
    with path.open("xb") as f:
        f.write(gzip.compress(msg,compresslevel=5,mtime=0))


def study(index):
    t0=process_time()
    flags,offers=room(index)
    saved={name:start(name).save() for name in ROLES}
    rounds=[]
    for j,p in enumerate(offers):
        cache={}
        outcomes={}
        for role in ROLES:
            a=start(role)
            a.restore(saved[role])
            weights=a.weights()
            tag=sha256(weights.tobytes()).hexdigest()
            before=a.save()
            if tag not in cache:
                row,events,visual,reading,ms=trial(index,j,flags,p,a)
                after=a.save()
                a=start(role)
                a.restore(before)
                cache[tag]=(row,events,visual,ms)
                value=replay(a,events,visual)
                assert value==reading and after==a.save()
            else:
                row,events,visual,ms=cache[tag]
                value=replay(a,events,visual)
            saved[role]=a.save()
            outcomes[role]=dict(tag=tag,before=before,reading=value,after=saved[role],
                                weights=weights.tolist())
        packet={}
        for tag,(row,events,visual,ms) in cache.items():
            stream=[[asdict(h) for h in u] for u in events]
            packet[tag]=dict(motion=row,sight=[asdict(h) for h in visual],events=stream,ms=ms)
        rounds.append(dict(players=outcomes,streams=packet))
        print(index,j,[packet[t["tag"]]["motion"]["power"] for t in outcomes.values()],
              [v["reader"]["count"] for v in saved.values() if v["reader"]],
              round(process_time()-t0,2),flush=True)
    dump(ROOT/f"scene-{index}.json.gz",dict(index=index,flags=flags,params=offers.tolist(),
         rounds=rounds,cpu=process_time()-t0,pins=pins()))


if __name__=="__main__":
    import cv2
    cv2.setNumThreads(1)
    for i in map(int,sys.argv[1:] or range(12)):
        if not (ROOT/f"scene-{i}.json.gz").exists():
            study(i)
