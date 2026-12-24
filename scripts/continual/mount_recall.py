"""CL980. Separate appearance changes due to the grip from the wrist mounting."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from statistics import mean,median
from time import process_time
from unittest.mock import patch
import json
import math
import numpy as np

from . import wrist_invariance as previous
from .wrist_invariance import scene,sim,vision,job,score,pilot

ROOT = Path('artifacts/cl980_mount_recall')
MODEL = ROOT/'model.json'
ARCHIVE = previous.ROOT/'results.json'
ROLES = ('recall','raw','pooled','latest','once','fixed','zero')


def lens(base,dy,dz,pitch):
    class Turned(type(base)):
        def wrist(self,frame):
            l = super().wrist(frame)
            if not pitch:
                return l
            x,y,z = l.axes
            c,s = math.cos(math.radians(pitch)),math.sin(math.radians(pitch))
            return replace(l,axes=np.stack([x,c*y+s*z,c*z-s*y]))
    x,y,z = base.wrist_at
    return replace(Turned(**vars(base)),wrist_at=(x,y+dy,z+dz))


@contextmanager
def view(g,key,place,wrist):
    camera,room = place
    slot,dy,dz,pitch = wrist
    # The external camera and the attached lens change independently.
    with scene.view(g,slot,room):
        extra = lens(sim.motor.prior.rig_for(key['mode'],key['flex'])[0],dy,dz,pitch)
    with scene.view(g,camera,room):
        old = sim.motor.prior.rig_for
        def rig_for(mode,flex):
            rig,sensor = old(mode,flex)
            class Rig(type(rig)):
                def wrist(self,frame):
                    return extra.wrist(frame)
            return Rig(**vars(rig)),sensor
        with patch.object(sim.motor.prior,'rig_for',rig_for):
            yield


def observe(key,level,angle,delta=None):
    from .desk_marks import black_face
    rig,sensor = sim.motor.prior.rig_for(key['mode'],key['flex'])
    if delta:
        rig = lens(rig,*delta)
    stream = sim.play.desk.optics.Stream(rig,sensor,True,key['seed']+210000)
    values = []
    with vision.ready.panel.mount(angle,level):
        w = sim.play.desk.World(rig,key['seed'],'drop')
        frame = replace(w.sample(-1.),fingers=None,ball=None)
        for i in range(5):
            image = stream.image(-1.9+i*.032,lambda t:frame)
            stream.index += 1
            center,shape = black_face(image)
            if shape is None:
                continue
            a,b = np.sqrt(np.linalg.eigvalsh(shape))
            axis = np.linalg.eigh(shape)[1][:,0]
            if axis[1]<0:
                axis = -axis
            height = (center-np.array(image.shape[1::-1])/2)@axis
            values.append([float(a/b),float(height),*map(float,center),float(b),
                           math.degrees(math.atan2(axis[0],axis[1]))])
    return [median(v) for v in zip(*values)] if values else None


def gather(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    old = json.loads(ARCHIVE.read_text())
    train,test = [],[]
    with job.room.view(g):
        for key,level,angle,j in pilot.offers(g):
            if level is None:
                continue
            refs = [r for r in old['train'] if r['seed']==key['seed']]
            offsets = [(0.,0.),*((u,v) for u in (-.010,.010) for v in (-.006,.006))]
            for a,((y,z),r) in enumerate(zip(offsets,refs,strict=True)):
                x = observe(key,level,angle,(y,z,0.))
                assert (x and x[:2])==r['value']
                train.append(dict(seed=key['seed'],group=5*g+a,x=x,y=r['label']))
    for (key,level,angle,j),place in scene.offers(g):
        if j>=6:
            continue
        b = int(j in (2,3))
        sign = (-1)**(g+b)
        wrist = ((g+2*b)%4,.012*sign,.008*(-1)**(b+g//2),2.*sign)
        with view(g,key,place,wrist):
            x = observe(key,level,angle)
        prior = next(r for r in old['test'] if r['seed']==key['seed'])
        test.append(dict(group=g,j=j,seed=key['seed'],x=x,y=prior['label'],angle=angle))
    return train,test,process_time()-start


def train(rows,fallback):
    changes,observed = [],[]
    for group in sorted({r['group'] for r in rows}):
        v = [r for r in rows if r['group']==group and r['x']]
        a = np.array([r['x'] for r in v])
        changes.extend(a-a.mean(axis=0))
        b = np.array([[r['x'][0],r['y']] for r in v if r['y'] is not None])
        observed.extend(b-b.mean(axis=0))
    x = np.array(changes)
    u,y = np.array(observed).T
    slope = float(u@y/(u@u))
    a = (x[:,0]@x[:,2:])/(x[:,0]@x[:,0])
    z = x[:,2:]-np.outer(x[:,0],a)
    precision = np.linalg.inv(z.T@z/len(z)+np.eye(4))
    return dict(slope=slope,projection=a.tolist(),precision=precision.tolist(),fallback=fallback)


def estimate(model,entries,x,role):
    if not x or role=='zero':
        return 0.
    intercept,b,c = model['fallback']
    prior = intercept+b*x[0]+c*x[1]
    if not entries or role=='fixed':
        return prior
    if role=='latest':
        entries = entries[-1:]
    if role=='once':
        entries = entries[:1]
    weights,values = [],[]
    for old,label in entries:
        delta = x[0]-old[0]
        v = label+model['slope']*delta
        d = np.subtract(x[2:],old[2:])
        if role!='raw':
            d -= np.multiply(model['projection'],delta)
        w = math.exp(-.5*float(d@model['precision']@d)) if role in ('recall','raw') else 1.
        weights.append(w)
        values.append(v)
    lack = 1.-max(weights)
    return (lack*prior+sum(w*v for w,v in zip(weights,values)))/(lack+sum(weights))


def grade(model,rows):
    results = []
    for g in range(4):
        entries = []
        for r in [r for r in rows if r['group']==g]:
            assert len(results)==6*g+r['j']
            predictions = {k:estimate(model,entries,r['x'],k) for k in ROLES}
            results.append(dict(r,predictions=predictions))
            if r['y'] is not None and r['x']:
                entries.append((r['x'],r['y']))
    def measure(indices,omit=None):
        group = [r for r in results if r['j'] in indices and r['group']!=omit]
        out = dict(n=len(group),missing=sum(not r['x'] for r in group))
        for k in ROLES:
            errors = [abs(r['predictions'][k]-r['angle']) for r in group]
            out[k] = dict(mae=mean(errors),within=sum(x<=1 for x in errors),maximum=max(errors))
        return out
    later = [1,3,4,5]
    parts = dict(later=measure(later),new=measure([0,2]),restore=measure([4]),all=measure(range(6)))
    omit = [measure(later,g) for g in range(4)]
    m,r = parts['later'],parts['restore']
    checks = dict(error=m['recall']['mae']<.85,within=m['recall']['within']>=12,
                  stable=all(p['recall']['mae']<min(p[k]['mae'] for k in ('fixed','pooled')) for p in [m,*omit]),
                  returning=r['recall']['mae']<r['latest']['mae'])
    return dict(results=results,parts=parts,omit=omit,checks=checks,credit=m['recall']['mae']<m['raw']['mae'])


def main():
    start = process_time()
    old = json.loads(ARCHIVE.read_text())
    assert all(score.base.digest(k)==v for k,v in old['pins'].items())
    with ProcessPoolExecutor(4) as pool:
        a,b,cpu = zip(*pool.map(gather,range(4)))
    rows = sum(a,[])
    model = train(rows,old['models']['position'])
    MODEL.write_text(json.dumps(model,allow_nan=False)+'\n')
    data = grade(model,sum(b,[]))
    files = {MODEL,ARCHIVE,Path(__file__),ROOT/'PROTOCOL.md',Path(scene.__file__),Path(job.room.__file__),
             Path('scripts/continual/desk_marks.py'),Path(sim.play.desk.optics.__file__)}
    data.update(training=rows,cpu=sum(cpu)+process_time()-start,
                pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(data,allow_nan=False)+'\n')
    print(model,data['checks'],data['credit'],data['cpu'])
    for k,p in data['parts'].items():
        print(k,p['missing'],[(u,round(p[u]['mae'],2),p[u]['within']) for u in ROLES])


if __name__=='__main__':
    main()
