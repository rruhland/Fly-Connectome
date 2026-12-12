"""Can a local joint response actually deliver the desired impact? Teacher only."""
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(4000)
import numpy as np
from . import tt1880_joint_impulse as U
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1881_inverse_impact')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'effects.npz'
P,R = U.P,U.R
TARGET = np.array([0.,-8.,1.5,0.,0.])
SCALE = np.array([5.,4.,.55,.025,.025])
ROLES = ['prior','direction','size','joint','strong','opposite','offset_free']


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(U.__file__),U.PLAN,U.A.ROOT/'summary.json',
             ROOT.parent/'tt1825_departure_limits/summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        target=TARGET.tolist(),scale=SCALE.tolist(),roles=ROLES,
        method='Teacher diagnosis of verified TT1820 interior own-half losses in '
        'TT1880. Fit actual local yaw, pitch, velocity impulse size and tangent '
        'location responses to direct joint changes, ignoring departures outside '
        'the rim or with near-zero impulse. Aim for TT1825 at fixed offset, '
        'test pitch alone, size alone, joint, 1.65 times the joint solution, '
        'its negative and joint without offset cost. Score in native contact '
        'with refreshed feedback, no unobserved downstream optical changes. '
        'Measure approach and departure, retained face contacts, spin not '
        'constrained. Future data used by the teacher only. No policy claim.',
        gate='At least eight of 25 awards from joint target, beat either '
        'component and its negative, median pitch lower and magnitude higher. '
        'Otherwise do not distill this inverse.'))


def coordinates(d):
    a,f = d['approach'],d['exit']
    impulse = f[...,2:5]-a[...,15:18]
    mag = np.linalg.norm(impulse,axis=-1)
    yaw = np.degrees(np.arctan2(impulse[...,0],impulse[...,1]))
    pitch = np.degrees(np.arctan2(impulse[...,2],np.linalg.norm(impulse[...,:2],axis=-1)))
    unit = a[...,7:10]
    off = a[...,1:4]-a[...,4:7]
    tangent = off-unit*(off*unit).sum(-1,keepdims=True)
    valid = (f[...,1]>0)&(mag>2.)&(f[...,8]<.0759)&(impulse[...,1]>0)
    return np.stack([yaw,pitch,mag,tangent[...,0],tangent[...,2]],axis=-1),valid


def inverse(response,mask):
    p = U.params()
    diff = (response-response[0])/SCALE
    mask = mask.copy()
    mask[0] = False
    x,y = p[mask],diff[mask]
    w = np.minimum(1.,3./np.maximum(.1,np.linalg.norm(y,axis=1)))
    g = np.linalg.solve(x.T@(x*w[:,None])+.18*np.eye(x.shape[1]),x.T@(y*w[:,None]))
    targets = np.eye(5)[[1,2]]*(TARGET/SCALE)
    def solve(m,t):
        return np.linalg.solve(m@m.T+.12*np.eye(len(m)),m@t)
    pitch,speed = [solve(g,v) for v in targets]
    joint = pitch+speed
    free = solve(g[:,:3],targets.sum(0)[:3])
    return np.clip([np.zeros(10),pitch,speed,joint,1.65*joint,-joint,free],-1.6,1.6)


def summarize(d):
    y = d['legal']
    x,valid = coordinates(d)
    stats = []
    for k,name in enumerate(ROLES):
        idx = valid[:,k]&valid[:,0]
        delta = x[idx,k]-x[idx,0]
        stats.append(dict(name=name,scored=int(y[:,k].sum()),paired=int(idx.sum()),
            delta=np.median(delta,axis=0).tolist() if len(delta) else None,
            center_mm=float(np.median(np.linalg.norm(delta[:,3:],axis=1))*1000) if len(delta) else None,
            both=int(((delta[:,1]<0)&(delta[:,2]>0)).sum()),
            blade_vy=float(np.median(d['approach'][idx,k,11]-d['approach'][idx,0,11])) if len(delta) else None))
    return stats


def run(slot):
    cfg = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in cfg['pins'].items())
    rows,d = U.load()
    src = {r['prefix']:r for r in _read(U.A.ROOT/'summary.json')['rows']}
    idx = [i for i,r in enumerate(rows) if src[r['prefix']]['contact']=='inside' and
           src[r['prefix']]['terminal']=='own_half']
    assert len(idx)==25
    keys = [rows[i]['prefix'] for i in idx]
    x,v = coordinates(d)
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    inject = P.V.C.B.inject
    R.compiler.cache_clear()
    notes,actual = [],[]
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]),patch.object(
            P.V.C.B,'inject',lambda code:U.instrument(inject(code))):
        for i,item in zip(idx,U.items(m,keys),strict=True):
            r = rows[i]
            edits = inverse(x[i],v[i])
            z,note = U.measure(a,sim,m,item,np.einsum('ij,jkl->ikl',edits,U.basis(r['x'])))
            np.testing.assert_allclose(z['exit'][0],d['exit'][i,0],atol=1.e-7)
            notes.append(dict(prefix=r['prefix'],launch=r['launch'],stable=int(v[i].sum()),
                         bank_wins=int(d['legal'][i].sum()),**note))
            actual.append(dict(edits=edits,**{k:z[k] for k in ('legal','approach','exit','landing')}))
    results = {k:np.stack([a[k] for a in actual]) for k in actual[0]}
    np.savez_compressed(DATA,**results)
    s = summarize(results)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),data=_hash(DATA),rows=notes,stats=s,
         parts=[_hash(U.ROOT/f'part-{i}.json') for i in range(U.BATCHES)]))
    print(s)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
