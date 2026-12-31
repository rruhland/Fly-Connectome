"""CL1998. Private held scene builder, score labels and public optical extraction."""
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import gzip
import json
from time import process_time

import cv2
import numpy as np

from . import field_session_score as sim, release_optics_images as hand
from . import ready_orientation_scene as scene, ready_orientation_gravity as previous
from . import support_arc, descent_reference_pixels as pixels

ROOT = Path("artifacts/cl1998_descent_reference")
PROFILES = ("desk","lateral","depth")
ANGLES = (-4.,0.,4.)
SEED = 199871
PILOT = 199804
N = 12


@dataclass(frozen=True)
class Rig(scene.camera.Rig):
    angle: float = 0.

    def table(self):
        return scene.roll(super().table(),self.angle)


def setup(root,index):
    rng = np.random.default_rng(root+index*100)
    launch = sim.d.draw(rng,8,60,"desk").params
    same = np.broadcast_to(launch[0],launch.shape).copy()
    same[:,115:121] = launch[:,115:121]
    same[:,138:141] = launch[:,138:141]
    seeds = rng.integers(8_000_000,8_900_000,(8,2))
    mount = int(rng.integers(2_000_000,2_900_000))
    a,b = sim.view(mount,True,"proxy")._streams
    sign = 1 if index>=6 else -1
    angle = sign*rng.uniform(2.5,8.)
    rig = Rig(**asdict(a.rig),angle=np.deg2rad(angle))
    side = replace(a.cfg,gain=rng.uniform(.82,.99),quality=int(rng.integers(75,96)),
                   shutter_s=rng.uniform(.023,.032))
    slant = (-1 if index%4==0 else 1)*4. if index%2==0 else 0.
    style = "office" if slant else "texture"
    # Alternate the speed signs independently of inclination and camera roll.
    same[:,108] = np.deg2rad([ANGLES[(index+i)%3] for i in range(8)])
    lateral = rng.uniform(.075,.095,8)*(-1 if index%6<3 else 1)
    depth = rng.uniform(.14,.18,8)*np.where((np.arange(8)+index)%2==0,1.,-1.)
    start = rng.uniform(-.024,.024,8)
    return same,seeds,rig,side,b.cfg,style,slant,lateral,depth,start


def trial(root,index,step,profile,*,debug=False):
    launches,seeds,rig,side,wrist,style,slant,lateral,depth,start = setup(root,index)
    seed,person = map(int,seeds[step])
    p = launches[step].copy()
    if profile in ("lateral","depth"):
        p[119] = lateral[step]
    if profile=="lateral":
        p[118] = 0.
    if profile=="depth":
        p[115] = start[step]
        p[118] = depth[step]
    case = profile if profile in hand.NEGATIVES else "drop"
    q = sim.c.stationary(p,p[115:118],p[118:121],p[138:141],tilt=p[108])
    world = sim.c.Court(q)
    exposures = sim.cam.Cameras(seed,rig=rig,side=side,wrist=wrist,mode="mjpg")
    lens = rig.table()
    exposures._streams[0].full.background = scene.background(
        lens,index+root,style,np.deg2rad(slant))
    camera = hand.Render(exposures,person,case)
    history,watch = pixels.Clip(),support_arc.Follow()
    data = world.start
    first = strict = None
    hits = []
    begin = process_time()
    computation = []
    for k in range(22):
        frames = camera.step(data)
        now = float(data[-1,0])
        if k==0:
            frozen = previous.inspect(camera.images.empty_side.bgr)[2]
        t0 = process_time()
        history.read(now,camera.blade,frames,camera.images)
        computation.append((process_time()-t0)*1000.)
        _,modes,_ = watch.read(now,camera.blade,frames,camera.images)
        if modes["arc"] and first is None:
            first = now
        if modes["strict"] and strict is None:
            strict = now
        data = world.step(np.zeros((1,5)),dense=True)[0]
        hits.extend(data[data[:,sim.c.CLOSING]>0,0].tolist())
    elapsed = process_time()-begin
    if debug:
        age = side.age_s
        print("angle roll bias",np.rad2deg(p[108]),np.rad2deg(rig.angle),frozen,
              "speed",p[118:121],"side",side.age_s,side.period_s,"first",first,"hit",hits)
        for r in history.rows:
            if r.stamp<-.04:
                continue
            t = max(0.,r.stamp-age)
            pos = p[115:118]+t*p[118:121]-np.array([0.,0.,4.905*t*t+.0082*t])
            ideal = lens.project(pos)
            rad = .020*lens.focal/((pos-lens.eye)@lens.axes[2])
            fmt = lambda point: " ".join("%6.2f"%v for v in point) if point is not None else "*"
            dif = lambda point: fmt(np.array(point)-np.r_[ideal,rad]) if point else "*"
            good = not hits or t<hits[0]
            print("%5.3f %6.3f"%(r.stamp,r.read),fmt(r.raw),fmt(r.spot),end=' ')
            if good:
                print("bias",dif(r.raw),dif(r.spot))
            else:
                print()
    return dict(index=index,step=step,profile=profile,style=style,slant=slant,
                tilt=p[108],roll=rig.angle,initial=p[115:121],focal=lens.focal,
                seed=seed,hits=hits if case=="drop" else [],cue=first,strict=strict,
                cpu=elapsed,ms=computation,
                prior=asdict(frozen),normal=history.mark.normal if history.mark else None,
                center=history.mark.center if history.mark else None,
                frames=[asdict(m) for m in history.rows])


def save(name,rows,cpu):
    blob = json.dumps(dict(rows=rows,cpu=cpu),allow_nan=False,separators=(",",":"),
                      default=lambda x:x.tolist())
    with (ROOT/(name+".json.gz")).open("xb") as out:
        out.write(gzip.compress(blob.encode(),mtime=0))


def load(name):
    return json.loads(gzip.decompress((ROOT/(name+".json.gz")).read_bytes()))


def panel(name):
    cv2.setNumThreads(1)
    start = process_time()
    rows = []
    if name=="pilot":
        for i in (0,1,3,7,8,10):
            for k in range(2):
                for profile in PROFILES:
                    rows.append(trial(PILOT,i,k,profile))
            print(name,i,len(rows),round(process_time()-start,2),flush=True)
    elif name in PROFILES:
        for i in range(N):
            for k in range(8):
                rows.append(trial(SEED,i,k,name))
            print(name,i,len(rows),round(process_time()-start,2),flush=True)
    elif name=="negative":
        for i in range(N):
            for profile in ("still","carry","line"):
                rows.append(trial(SEED,i,0,profile))
            print(name,i,len(rows),round(process_time()-start,2),flush=True)
    else:
        raise ValueError(name)
    save(name,rows,process_time()-start)


if __name__=="__main__":
    import sys
    panel(sys.argv[1])
