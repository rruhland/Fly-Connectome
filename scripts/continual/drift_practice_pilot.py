"""CL1983. Fixed-world stationary drops and settled changes of joint posture."""
from pathlib import Path
from hashlib import sha256
from time import process_time
import gzip
import json

import numpy as np

from . import drift_practice as motor,field_rates_score as audit
from .field_rates_score import c,d

ROOT=Path("artifacts/cl1983_drift_practice")
PLAN=ROOT/"PROTOCOL.md"
PILOT=ROOT/"pilot.json.gz"
LEVELS=(-18,-12,-6,0,6,12,18)
KINDS=("tilt","spin","mixed","opposite","none")


def draw(kind,n,seed=198301):
    rng=np.random.default_rng(seed)
    drops=d.draw(rng,n,60,"desk")
    p=drops.params
    angle,rotation={"tilt":(4.,0.),"spin":(0.,-25.),"mixed":(2.,-12.5),
                    "opposite":(-2.,12.5),"none":(0.,0.)}[kind]
    p[:,108]=np.deg2rad(angle+rng.uniform(-.8,.8,n))
    p[:,138]+=rotation
    old=p[:,121:124]
    normal=c.stationary(p[0],(0.,0.,.22),tilt=0.)[121:124]
    x,y,z=normal
    u=np.hypot(x,z)
    old[:]=normal*np.cos(p[:,108,None])+np.sin(p[:,108,None])*[-x*y/u,u,-z*y/u]
    return drops


def prepare(p,offset):
    # Rehearse without an incoming ball. Insert the actual release only once
    # the arm is settled. No per-release alignment of the ball to the face.
    n=len(p)
    z=np.zeros((n,5))
    target=z.copy()
    target[:,1:4]=offset
    prep=motor.incline(z,target)
    commands=np.concatenate((prep,np.repeat(target[:,None,:],32,axis=1)),axis=1)
    safe(commands,np.ones(commands.shape[:2],bool),z)
    blank=p.copy()
    blank[:,115:118]=[0.,0.,22.]
    first=c.Court(blank)
    samples=first.advance(commands)
    assert not (samples[:,:,c.CLOSING]>0.).any()
    last=samples[:,-1]
    np.testing.assert_allclose(last[:,c.Q],samples[:,-2,c.Q],atol=1.e-8)
    q=p.copy()
    q[:,110:115]=target
    q[:,121:124]=last[:,c.NORMAL]
    # Preserve the rigid face shift. Wait out free vibrations before starting.
    q[:,124:127]=last[:,c.FACE]-last[:,c.FLEX,None]*last[:,c.NORMAL]
    q[:,127]=q[:,126]
    world=c.Court(q)
    np.testing.assert_allclose(world.start[:,c.Q],last[:,c.Q],atol=1.e-8)
    cost=np.linalg.norm(np.diff(samples[:,:,c.Q],axis=1,prepend=z[:,None]),axis=2).sum(1)
    return world,q,cost


def safe(commands,active,home):
    rate=np.diff(commands,axis=1,prepend=home[:,None])
    accel=np.diff(rate,axis=1,prepend=np.zeros_like(home[:,None]))
    assert abs(commands).max()<=34 and abs(rate).max()<=8 and (abs(accel[active])<=4).all()


def execute(drops,w,offset):
    n,total=drops.errors.shape
    offset=np.broadcast_to(offset,(n,3))
    world,p,cost=prepare(drops.params,offset)
    start=world.start
    camera=d.Side(drops,start)
    actual=np.rint(start[:,2:5])
    ref=offset.copy()
    rate=np.zeros_like(ref)
    prev_q=actual.copy()
    sample=start
    cmd=p[:,110:115].copy()
    logs=[]
    for k in range(total):
        gap,speed,active=camera.read(k)
        q=np.rint(sample[:,2:5])
        rate=motor.move(w,offset,ref,rate,q-actual,q-prev_q,gap,speed)
        rate[~active]=0.
        ref=ref+rate
        prev_q=q
        cmd[:,1:4]=ref
        dense=world.step(cmd,dense=True)
        logs.append((dense,cmd.copy(),active.copy()))
        sample=dense[:,-1]
        camera.record(dense)
    history,u,active=(np.stack(x,axis=1) for x in zip(*logs))
    safe(u,active,p[:,110:115])
    held=world.advance(np.repeat(u[:,-1:],15,axis=1))
    # Preserve the true physical labels, measure motion relative to settled
    # encoders and targets so the offset does not add a spurious initial jump.
    hist=history.copy()
    hist[:,:,:,c.Q]-=start[:,None,None,c.Q]
    held[:,:,c.Q]-=start[:,None,c.Q]
    rows=audit.measured(hist,u-p[:,None,110:115],active,held)
    for i,row in enumerate(rows):
        hits=history[i][history[i,:,:,c.CLOSING]>0]
        dy=hits[:,13]-hits[:,7]
        row.update(prepare=float(cost[i]),travel=float(abs(u[i]).max()),
                   drift=float(dy[1]-dy[0]) if len(dy)>1 else None,
                   lateral=dy[:3].tolist(),tilt=p[i,121:124].tolist())
    return rows


def pins(files):
    return {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files}


def sources():
    return {PLAN,Path(__file__),c.CPP,c.CPP.with_name("sliding_impact.inc"),c.CPP.with_name("fast_impact.cpp"),
            d.OLD,d.CURVES,audit.MOTORS["desk"],*[Path(m.__file__) for m in (c,d,audit,motor,motor.field_rates)]}


def run():
    t=process_time()
    w=np.load(audit.MOTORS["desk"])["weights"]
    record={}
    for kind in KINDS:
        offers=draw(kind,96)
        group=record[kind]={}
        for bias in LEVELS:
            rows=group[bias]=execute(offers,w,bias)
            r=audit.summary(rows)
            v=[x["drift"]*1.e3 for x in rows if x["drift"] is not None]
            print(kind,bias,r["runs"][:3],r["powers"],len(v),round(float(np.median(v)),1),
                  round(r["measured"][2]),round(np.mean([x["prepare"] for x in rows]),1),flush=True)
    data=dict(rows=record,cpu=process_time()-t,pins=pins(sources()))
    with PILOT.open("xb") as f:
        f.write(gzip.compress(json.dumps(data,allow_nan=False).encode(),mtime=0))


if __name__=="__main__":
    run()
