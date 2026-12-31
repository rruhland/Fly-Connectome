"""Independent free releases. Simulation labels are kept outside the measurement."""
from dataclasses import replace
from pathlib import Path
from hashlib import sha256
from time import process_time
import gzip
import json
import sys

import numpy as np

from . import rebound_pair_score as base, release_optics_images as images
from . import desk_physics_challenge as laws
from .rebound_pair_score import lens as cam, court, field_drops

ROOT = Path("artifacts/cl2108_drop_curve")
PILOT = ROOT/"PROTOCOL.md"
LEVELS = (.080,.130,.204)


def pin(paths):
    return {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
            for p in sorted(set(paths))}


def sources():
    return {PILOT,Path(__file__),court.CPP,court.CPP.with_name("fast_impact.cpp"),
            court.CPP.with_name("sliding_impact.inc"),court.CPP.with_name("desk_marks.py"),
            field_drops.OLD,field_drops.CURVES,
            *(Path(m.__file__) for m in (base,cam,cam.optics,court,field_drops,images,laws))}


def store(path,data):
    with path.open("xb") as f:
        f.write(gzip.compress(json.dumps(data,allow_nan=False,separators=(",",":")).encode(),mtime=0))


def read(path):
    data = json.loads(gzip.decompress(path.read_bytes()))
    assert pin(map(Path,data["pins"]))==data["pins"]
    return data


def scene(seed,i,stress=False):
    rng = np.random.default_rng([seed,i])
    u = rng.uniform
    tilt = u(-.6,.6) if not stress else u(-2.2,2.2)
    lens = replace(cam.optics.Rig(),blade_gain=1.,table_at=(u(.47,.51),u(-.06,-.026),u(.14,.167)),
                   table_aim=(-1.,u(-.016,.016),u(-.094,-.067)),table_f=u(548.,580.))
    side = replace(cam.SIDE,period_s=u(.031,.0335),shutter_s=u(.016,.032),age_s=u(.032,.056),
                   skip_probability=u(.04,.12),noise_px=u(.3,.8),jitter_s=u(.0002,.0015),
                   process_s=.00481,quality=int(rng.integers(77,93)))
    if stress:
        side = replace(side,period_s=u(.036,.045),shutter_s=.032,
                       noise_px=1.4,jitter_s=.003,drop_probability=.07)
    return tilt,lens,side


def drop(seed,i,j,settings,*,stress=False,shift=0.,hold=False,missing=False):
    rng = np.random.default_rng([seed,i,j,108])
    u = rng.uniform
    tilt,lens,side = scene(seed,i,stress)
    p = field_drops.models()[0][i%4].copy()
    p[106] = 0.
    level = j%3
    height = LEVELS[level]+u(-.006,.006)
    position = [u(-.007,.007)+shift,u(-.007,.007),height+.026]
    velocity = [u(-.02,.02),u(-.02,.02),0.]
    spin = u(-1.,1.,3)
    if stress:
        velocity = [u(-.09,.09),u(-.08,.08),u(-.07,.07)]
        spin *= [10.,3.,3.]
    if missing:
        position[1] = .11
    p = court.stationary(p,position,velocity,spin,tilt=np.deg2rad(tilt))
    world = court.Court(court.config(p,law=settings))
    path = world.advance(np.zeros((1,19,5)),dense=True)
    rows = np.vstack((world.start,path.reshape(-1,26)))
    if hold:
        rows[:,1:] = rows[:1,1:]
    return rows,(int(rng.integers(1,10**7)),lens,side)


def record(samples,view,kind,save=None,hand=True):
    """Generate only side observations. No automatic camera or release actions."""
    seed,lens,cfg = view
    sensor = cam._Stream(cfg,False,lens,kind,seed)
    sensor.next -= .45
    if kind=="mjpg":
        extra = images.Hand(samples[0,12:15],seed,"drop")
        if hand:
            sensor.full = images._Exposure(sensor.full,cfg,extra,cam.geometry(samples[0]))
        if save is not None:
            old = sensor.full.image
            def save_sample(t,lookup):
                im = old(t,lookup)
                save(t,im)
                return im
            sensor.full.image = save_sample
    visible = list(sensor.read_until(samples[-1,0],samples,0.))
    registration = [a for t,_,a,_ in visible if t<-.20 and a is not None]
    if len(registration)<3:
        return
    blade = np.median(registration,axis=0).tolist()
    rows = [dict(stamp=t,sampled=float(np.ceil(finish*30)/30),
                 marks=[None if face is None else list(face[:2]),ball,None],wrist=None)
            for t,finish,face,ball in visible if t>=-.20]
    return dict(profile="wait1",reason="synthetic side observations",blade=blade,locks=[],rows=rows)


def sample(seed,i,j,level,name,sensor,**kwargs):
    settings = laws.law_at(name,level)
    samples,view = drop(seed,i,j,settings,**kwargs)
    data = record(samples,view,sensor)
    hits = court.contacts(samples)
    return dict(i=i,j=j,level=level,name=name,kind=sensor,record=data,
                hit=hits[0].tolist() if len(hits) else None)


def pilot():
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    rows = []
    for sensor,n in (("proxy",8),("mjpg",2)):
        for i in range(n):
            for law in (("constant","speed"),("disk","both"))[i%2]:
                for j in range(12):
                    rows.append(sample(210801,i,j,.63,law,sensor))
            print(sensor,i,len(rows),round(process_time()-start,2),flush=True)
    store(ROOT/"pilot.json.gz",dict(rows=rows,pins=pin(sources()),cpu=process_time()-start))


if __name__=="__main__":
    pilot()
