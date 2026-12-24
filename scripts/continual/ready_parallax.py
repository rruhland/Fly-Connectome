"""CL821. Estimate roll from the face during an already requested Ready motion."""
from dataclasses import replace
from hashlib import sha256
import json
from math import atan2, degrees
from pathlib import Path
from statistics import mean,median
import subprocess
from time import process_time

import numpy as np
from . import scene_ready as archive, static_ambiguity as witness, visual_level
from .unseen_mount import rotation

ROOT=Path('artifacts/cl821_ready_parallax')
sim=archive.sim
optics=witness.optics
TICK=360/4096


def nominal(encoders):
    # Known nominal arm, device zero, and encoder resolutions. No scene inputs.
    js="""
    const {pose,ready,degrees}=require('./scripts/continual/delayed_contacts.cjs');
    const initial=pose(ready);
    const displacements=JSON.parse(require('fs').readFileSync(0,'utf8')).map(q=>{
      const p=pose(q.map((v,i)=>ready[i]+v/degrees));
      return initial.slice(0,3).map((x,i)=>p[i]-x);
    });
    process.stdout.write(JSON.stringify(displacements));
    """
    q=np.rint(np.array(encoders)/TICK)*TICK
    return json.loads(subprocess.check_output(['node','-e',js],input=json.dumps(q.tolist()),text=True))


def observe(images):
    from .desk_marks import black_face
    rows=[]
    for im in images:
        center,shape=black_face(im)
        angle=None if shape is None else visual_level.ellipse(shape)
        if angle is not None:
            rows.append([*center,angle])
    return rows


def estimate(before,after,displacement):
    _,y,z=displacement
    travel=1000*np.hypot(y,z)
    valid=min(len(before),len(after))>=3
    raw=median(r[2] for r in before) if before else 0.
    u,v=np.median(after,axis=0)[:2]-np.median(before,axis=0)[:2] if valid else (0.,0.)
    length=np.hypot(u,v)
    accepted=bool(valid and travel>=5 and length>=5)
    # Signed angle from (y,-z) to image displacement in right/down coordinates.
    turn=degrees(atan2(y*v+z*u,y*u-z*v)) if accepted else None
    return dict(mm=travel,px=length,raw=raw,accepted=accepted,rotation=turn,
                inferred=raw-turn if accepted else 0.)


def relative(lens,grip,pivot,turn):
    # A transform fixed in the gripper frame. The world-frame pivot moves too.
    Q=grip@turn@grip.T
    return replace(lens,eye=pivot+Q@(lens.eye-pivot),axes=lens.axes@Q.T)


def separation(base,grip):
    # No flex, hand, room cue or ball. The two objects are identical in their
    # local camera frames. Only this evaluator uses actual geometry.
    rig=optics.Rig()
    turn=rotation(4)
    frame=optics.Frame(None,base,grip)
    wrist=rig.wrist(frame)
    table=rig.table()
    def rim(angle):
        R=grip@rotation(angle)
        return base+optics.PADDLE*optics.CIRCLE@R[:,:2].T+.006*R[:,2]
    a,b=rim(-2.),rim(2.)
    def distance(x,y):
        return float(np.linalg.norm(x-y,axis=1).max())
    return dict(side=distance(table.project(a),witness.rotate_lens(table,turn).project(b)),
                wrist=distance(wrist.project(a),relative(wrist,grip,base,turn).project(b)),
                wrong=distance(wrist.project(a),witness.rotate_lens(wrist,turn).project(b)))


def geometry(prep):
    checks=[]
    for v in prep:
        x=v['steps'][-1]
        n=np.array(x[5:8])
        right=optics.unit(np.cross([0.,1.,0.],n))
        grip=np.column_stack((right,np.cross(n,right),n))
        checks.append(separation(np.array(x[2:5]),grip))
    return {k:max(c[k] for c in checks) for k in checks[0]}


def collect(g):
    p=archive.path('bank',g)
    assert sha256(p.read_bytes()).hexdigest()==json.loads((archive.ROOT/'results.json').read_text())['hashes'][str(p)]
    for r,(key,level,angle,j,camera,room) in zip(sim.play.read(p),archive.study.cases(g),strict=True):
        assert r['seed']==key['seed'] and r['angle']==angle
        with archive.study.view(camera,room),archive.ready.prepared(angle,level,r['prefix']):
            rig,sensor=sim.motor.prior.rig_for(key['mode'],key['flex'])
            world=sim.play.desk.World(rig,key['seed'],'drop')
            stream=optics.Stream(rig,sensor,False,key['seed']+200000)
            def frames(stamps):
                for t in stamps:
                    yield stream.image(t,lambda s:replace(world.sample(s),ball=None,fingers=None))
                    stream.index+=1
            before=observe(frames(witness.STAMPS))
            assert np.allclose([x[2] for x in before],r['angles'])
            after=observe(frames([-.670+.032*i for i in range(5)]))
        prep=r['prefix']['prep']
        yield dict(seed=r['seed'],group=g,offer=j,before=before,after=after,angle=angle,
                   camera=camera,room=room,encoder=prep[-1]['measured'],geometry=geometry(prep))


def summarize(rows):
    if not rows:
        return dict(n=0)
    def errors(k):
        e=[abs(r['angle']-r.get(k,0.)) for r in rows]
        return dict(mae=mean(e),maximum=max(e),over3=sum(x>3 for x in e))
    return dict(n=len(rows),used=sum(r['accepted'] for r in rows),mm=median(r['mm'] for r in rows),
                px=median(r['px'] for r in rows),side=median(r['geometry']['side'] for r in rows),
                wrong=median(r['geometry']['wrong'] for r in rows),
                **{k:errors(k) for k in ('zero','raw','inferred')})


def grade(rows):
    moving=[r for r in rows if any(r['encoder'])]
    first=list({r['room']:r for r in reversed(rows)}.values())
    m=summarize(moving)
    x=m['inferred']
    return dict(all=summarize(rows),moving=m,first_visit=summarize(first),
                releases=summarize([r for r in rows if r['offer'] is not None]),
                waits=summarize([r for r in rows if r['offer'] is None]),
                accepted=summarize([r for r in rows if r['accepted']]),
                wrist=max(r['geometry']['wrist'] for r in rows),
                passed=m['used']>=.75*m['n'] and x['mae']<1 and x['over3']<2 and
                x['mae']<=.75*min(m['zero']['mae'],m['raw']['mae']))


if __name__=='__main__':
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    rows=[r for g in range(4) for r in collect(g)]
    displacements=nominal([r['encoder'] for r in rows])
    for r,t in zip(rows,displacements,strict=True):
        r.update(estimate(r['before'],r['after'],t),displacement=t)
    control=separation(np.array([.025,0,0]),np.eye(3))
    d=dict(rows=rows,control=control,summary=grade(rows))
    (ROOT/'results.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    print(d['summary']['moving'],control,process_time()-start)
