"""CL2012. Responsive rerendering for all observers. No labels pass to the player."""
from dataclasses import asdict,replace
import gzip
import json
from pathlib import Path
from time import process_time

import cv2
import numpy as np

from . import roll_play as player, roll_return_panel as old

ROOT = Path("artifacts/cl2012_roll_play")
SEED,PILOT = 201253,201204
FAMILY = old.FAMILY
PILOT_MODES = ("live","carry","short")


def schedule(root,i):
    """A, two camera remounts, different wall, remounted return and rotated wall."""
    rng = np.random.default_rng(root+i)
    p = old.settings.earlier.make(rng,FAMILY[i],6)
    sign = (-1 if i%2 else 1)
    tilt = sign*np.array([2.5,-2.5,3.,-2.,-3.,2.])
    drops = old.settings.orient(p,np.deg2rad(tilt))
    seeds = rng.integers(23_000_000,24_000_000,6)
    side,wrist = old.s.view(int(rng.integers(1900000,2900000)),True,"proxy")._streams
    rig = side.rig
    for j,params in enumerate(drops):
        at = np.add(rig.table_at,rng.uniform([-.015,-.021,-.009],[.015,.021,.009]))
        aim = np.add(rig.table_aim,rng.uniform([0.,-.025,-.015],[0.,.025,.015]))
        angle = (-1 if (i//2+j)%2 else 1)*np.deg2rad(rng.uniform(3.,6.))
        view = replace(rig,table_at=tuple(at),table_aim=tuple(aim),table_f=rig.table_f*rng.uniform(.96,1.04))
        lens = old.cameras.Rig(**asdict(view),angle=angle)
        exposure = replace(side.cfg,gain=rng.uniform(.80,.99),quality=int(rng.integers(72,95)),
                           shutter_s=rng.uniform(.023,.032))
        wall = root+i+(500 if j==3 else 0)
        slant = np.deg2rad(5.*sign) if j==5 else 0.
        yield params,int(seeds[j]),(exposure,wrist.cfg,lens,wall,slant)


def actor(mode):
    with np.load(old.CURVE) as donor:
        reset = "reset" if mode=="frozen" else "carry"
        learner = old.rates.Memory(donor["prior"],donor["gains"],mode=reset)
    library = old.player.Visits() if mode=="live" else player.Library(mode)
    return learner,library


def trial(mode,learner,library,gains,p,seed,config):
    side,wrist,rig,wall,slant = config
    cameras = old.s.cam.Cameras(seed,mode="mjpg",side=side,wrist=wrist,rig=rig)
    cameras._streams[0].full.background = old.room.background(rig.table(),wall,"texture",slant)
    images = old.hand.Render(cameras,seed,"drop")
    args = (learner.weights(),gains,learner.estimate().values(),library)
    motor = old.player.Session(*args,"live") if mode=="live" else player.Session(*args)
    pair = old.replay.Delivery(images,motor.vision)
    row,history,dense = old.s.run(p,motor,pair,details=True)
    old.replay.verify(row)
    row["before"] = learner.save()
    trace = old.guard.Trace()
    for obs,req,receipt in history:
        trace.observe(obs,req,receipt)
    reading = trace.reading()
    learner.update(reading)
    update = motor.finish()
    onset = getattr(motor,"first",None) or motor.orientation
    row.update(after=learner.save(),reading=asdict(reading) if reading else None,
               signal=motor.signal,slot=motor.slot,learned=motor.learned,
               prior=asdict(motor.prior),onset=asdict(onset),estimate=asdict(motor.orientation),
               initial_signal=getattr(motor,"initial_signal",None) or motor.signal,
               refined=getattr(motor,"refined",None),source=getattr(motor,"source",None),
               roll=asdict(motor.roll) if motor.roll else None,
               update=asdict(update) if update else None,decision=motor.decision,
               stop=next((req.reason for _,req,_ in history if req.ended),
                         "timeout" if row["active"] else "waiting"))
    t = row["start"]
    if row["end"]-t>=15:
        for name,points in (("issued",row["command"][t:t+15]),("measured",dense[0,t:t+15,-1,old.s.c.Q])):
            values = np.vstack((np.zeros(5),points))
            row["early_"+name] = old.s.audit.motion(values[None])[0].tolist()
    row["late"] = bool(row["hits"] and row["active"] and t/30.>=row["hits"][0][3])
    assert row["active"]==(row["decision"] is not None)
    return row


def episode(root,i,modes):
    start = process_time()
    with np.load(old.GAINS) as donor:
        gains = donor["gains"]
    actors = {k:actor(k) for k in modes}
    rows = []
    for j,(p,seed,config) in enumerate(schedule(root,i)):
        group = {}
        for mode in modes:
            group[mode] = trial(mode,*actors[mode],gains,p,seed,config)
        assert len({v["start"] for v in group.values()})==1
        rows.append(dict(i=i,j=j,seed=seed,group=FAMILY[i],tilt=p[108],roll=config[2].angle,
                         stage=j,arms=group))
        print(root,i,j,round(process_time()-start,2),flush=True)
    return dict(rows=rows,cpu=process_time()-start)


def load(name):
    return json.loads(gzip.decompress((ROOT/f"{name}.json.gz").read_bytes()))


def run(name):
    cv2.setNumThreads(1)
    if name=="pilot":
        indices,root,modes = (1,),PILOT,PILOT_MODES
    elif name=="study":
        indices,root,modes = range(len(FAMILY)),SEED,player.MODES
    else:
        raise ValueError(name)
    for i in indices:
        label = name if name=="pilot" else f"study-{i}"
        dest = ROOT/f"{label}.json.gz"
        if dest.exists():
            assert len(load(label)["rows"])==6
            continue
        out = episode(root,i,modes)
        data = json.dumps(out,allow_nan=False,separators=(",",":"),default=lambda a:a.tolist())
        with dest.open("xb") as stream:
            stream.write(gzip.compress(data.encode(),mtime=0))


if __name__=="__main__":
    import sys
    run(sys.argv[1])
