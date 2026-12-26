"""CL1505. Identify joint tracking errors at the intended time using earlier games."""
from functools import partial
from pathlib import Path
from unittest.mock import patch
import json
import sys

import numpy as np

from . import impact_speed_practice as expanded, intercept_memory as decoder
from .impact_speed_practice import old, prior, INTERFACE

ROOT = Path('artifacts/cl1505_measured_practice')
PLAN = ROOT/'PROTOCOL.md'
COORDS = ROOT/'measured.npz'
LOG = ROOT/'practice.json'
SOURCE = ROOT.parent/'cl1497_optical_action'


def sample(c,clock,q,ref):
    t = clock+c[10]
    j = int(t)
    if j < 10 or j+2 >= len(q):
        return
    v = c[5:10]
    u = (c[:5]-4*v)/(t-4.5)
    a = t-j
    at = q[j]+a*(q[j+1]-q[j])
    speed = .5*((1-a)*(q[j+1]-q[j-1])+a*(q[j+2]-q[j]))
    return np.stack([u,v,at-ref-c[:5],speed-v],axis=1)


def fit(rows):
    x = np.asarray(rows)
    if x.ndim != 3 or x.shape[1:] != (5,4) or not np.isfinite(x).all():
        raise ValueError('Expected finite joint rate and tracking error pairs')
    a = x[:,:,:2].transpose(1,0,2)
    b = x[:,:,2:].transpose(1,0,2)
    return np.linalg.solve(a.transpose(0,2,1)@a+.002*np.eye(2), a.transpose(0,2,1)@b)


def delivered(u,v,q,w):
    return (q+w[:,0,0]*u+w[:,1,0]*v, v+w[:,0,1]*u+w[:,1,1]*v)


def estimate(bank,files):
    from . import intercept_memory_trials as train
    seen = set()
    lessons = {}
    with np.load(old.COORDS) as f:
        banks = bank[1], f['coordinates']
    histories = sorted(SOURCE.glob('*/live-*.json.gz'))
    assert len(histories)==4
    for p in histories:
        for g in train.load(p, files)['games']:
            obs = [o for point in g['points'] for o in point['obs']]
            seen.update(point['card']['id'] for point in g['points'])
            for r in g['requests']:
                d = r['revision']
                if d['changed']:
                    continue
                key = r['choice']['f']
                idx, w = decoder.address(bank[0],np.array(key))
                c = w@banks[d['selected']][idx]
                h = obs[r['tick']:r['tick']+46]
                q = np.array([o[2] for o in h])
                ref = np.array(h[0][3])
                row = sample(c,r['clock'],q,ref)
                if row is not None:
                    lessons[row.tobytes()] = row
    x = np.stack(list(lessons.values()))
    return fit(x),len(x),sorted(seen)


def residual(z,arm,shift,initial,cap,f,limits,*,model,terminal):
    x,incoming,outgoing = old.fit.target(f,z)
    t,request,u,v = expanded.endpoints(z,initial,cap,f[2]*60.,terminal=terminal)
    q,speed = delivered(u,v,request,model)
    pose,ahead = np.split(arm.pose(np.vstack([q,q+.01*speed])),2)
    velocity = (ahead-pose)*6000.
    gap = x-pose[:,:3]-shift
    normal = -pose[:,3:]
    depth = (gap*normal).sum(1,keepdims=True)
    drive = (normal*velocity[:,:3]+gap*velocity[:,3:]).sum(1,keepdims=True)
    bounce = .9*incoming+normal*(old.RATIO*drive-(old.RATIO-.1)*(incoming*normal).sum(1,keepdims=True))
    lo,hi = limits[1:,:5]
    poses = np.column_stack([initial+(t-6.5)*u,request+v])
    violation = poses-np.clip(poses,np.tile(lo,2),np.tile(hi,2))
    return np.column_stack([(depth-.026)/.003,(gap-depth*normal)/.037,(bounce-outgoing)/.37,
                            violation/.006,.23*z,.42*(v-u)/cap])


def main():
    sys.setrecursionlimit(6000)
    from . import intercept_memory_trials as train
    files = {Path(m.__file__) for m in (expanded,old,decoder,train)}
    files.update([Path(__file__),PLAN,INTERFACE,old.COORDS,old.LOG])
    bank = train.training(files)[0]
    model,n,ids = estimate(bank,files)
    with np.load(INTERFACE) as data:
        terminal = .8*data['limits'][0,:5]
    pins = old.pins
    args = dict(COORDS=COORDS,LOG=LOG,pins=lambda f:pins(f|files),
                residual=partial(residual,model=model,terminal=terminal))
    with (patch.multiple(old,**args),
          patch.object(old.fit,'endpoints',partial(expanded.endpoints,terminal=terminal))):
        old.run()
    data = json.loads(LOG.read_text())
    data.update(model=model.tolist(),lessons=n,motor_ids=ids,cpu=prior.cpu())
    LOG.write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
    print(n,ids,data['cpu'],flush=True)


if __name__=='__main__':
    main()
