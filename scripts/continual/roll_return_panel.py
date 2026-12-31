"""CL2001. Independent responsive simulations with uncued camera changes."""
from dataclasses import asdict
import gzip
import json
from pathlib import Path
from time import process_time

import cv2
import numpy as np

from . import roll_return as player, ready_orientation_scene as room
from . import descent_reference_panel as cameras, release_optics_images as hand
from . import edge_return_panels as settings, edge_return_evidence as guard
from . import speed_curve_memory as rates, rebound_error_transfer as replay

ROOT = Path("artifacts/cl2001_roll_return")
CURVE = Path("artifacts/cl1981_speed_curve/curve-198103.npz")
GAINS = Path("artifacts/cl1992_edge_return/fit-all-199203.npz")
FAMILY = ("weak","lively","nonlinear","delayed","historical","lively","nonlinear","slow_weak")
SEED = 200153
PILOT = 200102
s = replay.s


def schedule(root,index):
    rng = np.random.default_rng(root+index)
    group = FAMILY[index]
    p = settings.earlier.make(rng,group,6)
    grip = (1 if index%2 else -1)*np.array([2.5,2.5,-2.5,-2.5,1.5,1.5])
    rows = settings.orient(p,np.deg2rad(grip))
    seeds = rng.integers(22000000,23000000,6)
    configs = []
    for stage in (0,1):
        seed = int(rng.integers(1900000,2900000))
        changed = stage==1 or index>=4
        a,b = s.view(seed,changed,"proxy")._streams
        sign = 1 if (index//2+stage)%2 else -1
        angle = np.deg2rad(sign*rng.uniform(3.5,6.5))
        rig = cameras.Rig(**asdict(a.rig),angle=angle)
        code = index+root+900*(stage if index>=4 else 0)
        configs.append((a.cfg,b.cfg,rig,code))
    for j,p in enumerate(rows):
        stage = int(j in (2,3))
        yield p,int(seeds[j]),configs[stage],stage


def exposure(seed,config):
    side,wrist,rig,code = config
    pair = s.cam.Cameras(seed,mode="mjpg",side=side,wrist=wrist,rig=rig)
    pair._streams[0].full.background = room.background(rig.table(),code,"texture")
    return hand.Render(pair,seed,"drop")


def agent():
    with np.load(CURVE) as donor:
        return rates.Memory(donor["prior"],donor["gains"])


def trial(actor,visits,gains,mode,p,seed,config):
    before = actor.save()
    motor = player.Session(actor.weights(),gains,actor.estimate().values(),visits,mode)
    pair = replay.Delivery(exposure(seed,config),motor.vision)
    row,history,dense = s.run(p,motor,pair,details=True)
    replay.verify(row)
    # Only the completed public trace feeds the motor update.
    visible = guard.Trace()
    for obs,req,receipt in history:
        visible.observe(obs,req,receipt)
    reading = visible.reading()
    actor.update(reading)
    update = motor.finish()
    row.update(before=before,after=actor.save(),reading=asdict(reading) if reading else None,
               signal=motor.signal,slot=motor.slot,learned=motor.learned,
               prior=asdict(motor.prior),estimate=asdict(motor.orientation),
               roll=asdict(motor.roll) if motor.roll else None,
               update=asdict(update) if update else None,decision=motor.decision,
               stop=next((req.reason for _,req,_ in history if req.ended),
                         "timeout" if row["active"] else "waiting"))
    t = row["start"]
    if row["end"]-t>=15:
        q = np.zeros((1,16,5))
        u = q.copy()
        q[0,1:] = dense[0,t:t+15,-1,s.c.Q]
        u[0,1:] = row["command"][t:t+15]
        row["early_issued"] = s.audit.motion(u)[0].tolist()
        row["early_measured"] = s.audit.motion(q)[0].tolist()
    row["late"] = bool(row["hits"] and row["active"] and t/30.>=row["hits"][0][3])
    assert row["active"]==(row["decision"] is not None)
    if row["active"]:
        assert abs(t/30.-row["decision"])<1.e-7
    return row


def run(name):
    cv2.setNumThreads(1)
    start = process_time()
    if name=="pilot":
        root,indices,modes = PILOT,(1,),("live","rotated")
    elif name=="held":
        root,indices,modes = SEED,range(len(FAMILY)),player.MODES
    else:
        raise ValueError(name)
    with np.load(GAINS) as archive:
        gains = archive["gains"]
    results = []
    for i in indices:
        actors = {k:(agent(),player.Visits()) for k in modes}
        for j,(p,seed,config,stage) in enumerate(schedule(root,i)):
            comparison = {}
            for mode,(learner,visits) in actors.items():
                row = trial(learner,visits,gains,mode,p,seed,config)
                comparison[mode] = row
            assert len({row["start"] for row in comparison.values()})==1
            results.append(dict(i=i,j=j,seed=seed,group=FAMILY[i],stage=stage,
                                tilt=p[108],roll=config[2].angle,arms=comparison))
            print(name,i,j,round(process_time()-start,2),flush=True)
    out = dict(rows=results,cpu=process_time()-start)
    packed = json.dumps(out,allow_nan=False,separators=(",",":"),default=lambda a:a.tolist())
    with (ROOT/(name+".json.gz")).open("xb") as dest:
        dest.write(gzip.compress(packed.encode(),mtime=0))


def load(name):
    return json.loads(gzip.decompress((ROOT/(name+".json.gz")).read_bytes()))


if __name__=="__main__":
    import sys
    run(sys.argv[1])
