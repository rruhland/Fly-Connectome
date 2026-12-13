"""Practice a full-speed sweep from an independently staged windup."""
from pathlib import Path
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2162_face_teacher as F, tt2231_authority_audit as A
from .tt4_transfer_trial import _read,_write,_hash

C,P,L,W,B = F.C,F.P,F.L,F.W,F.B
ROOT = Path('artifacts/tt2240_full_drive')
PLAN = ROOT/'protocol.json'
N = 31


def design():
    ROOT.mkdir()
    files = [Path(m.__file__) for m in (C,P,L,F,B,A,A.U)]
    files += [Path(__file__),F.PLAN,F.ROOT/'summary.json',A.ROOT/'summary.json',C.K.G.LIMITS]
    _write(PLAN,dict(pins={**_read(F.PLAN)['pins'],**W.T.G.B.A.pins(files)},
        method='Only the first 31 TT2102 alerts. Begin at optical onset. '
        'Stage a deeper pan and wrist windup and hold the two proximal axes '
        'at their commanded lower stops. Accelerate each axis at full allowed '
        'command rate from its own start time. Use TT2034 for pose and clock. '
        'Optimize on the unmodified shot only with TT2162 objective and '
        'noise, four batches of 24 plus 16 verification probes. Reissue '
        'original and new selected strokes under both signs of 1 mm onset '
        'height error. Compare contact time, face, speed and legal outcomes. '
        'Teacher experiment only. No live player change.',
        gate='Seek at least 10 nominal face wins on 31 and at least five of '
        'those retaining legal returns on both 1 mm variants. Otherwise '
        'do not distill this teacher.'))


def sweep(t,limits,pose,eta,z,j):
    assert j==C.A.J
    z = np.atleast_2d(z)
    stride,lo,hi = limits[:,:5]
    side = 1. if pose[0]>0 else -1.
    mirror = np.array([side,1.,1.,1.,side])
    # Staging and departure time are independently adjustable. Commands
    # after departure are at the allowed rate until the follow-through.
    stage = np.tile(pose,(len(z),1))
    stage[:,1:3] = lo[1:3]
    stage += mirror*([-.27,0,0,-.11,.06]+z[:,:5]*[.09,.022,.022,.105,.13])
    stage = np.clip(stage,lo,hi)
    start = eta-np.array([7.7,3.05,3.45,7.25,4.2])-z[:,5:]*[1.05,.93,.94,1.05,1.2]
    rate = .8*stride*mirror*[1.,1.,1.,1.,-.38]
    target = np.broadcast_to(t['ref'][:5],stage.shape).copy()
    u = np.zeros((len(z),32,5))
    for k in range(32):
        goal = stage+np.clip(k+1-start,0.,[10.,7.,7.,10.,7.])*rate
        u[:,k] = np.clip((np.clip(goal,lo,hi)-target)/stride,-.8,.8)
        target += stride*u[:,k]
    return u


def compare(a,m,sim,row,i,optics,old):
    r,p,w,c,latch = row
    t = w['ticks'][0]
    q,eta = C.K.predict(t['x'],optics)
    with patch.object(P,'motion',sweep):
        new = F.practice(a,m,sim,row,i,optics)
    u = np.vstack([P.motion(t,m.limits,q,eta,old['z'][i,96],C.A.J),
                   sweep(t,m.limits,q,eta,new['z'][96],C.A.J)])
    samples = []
    for dz in [0.,-.001,.001]:
        cut = c if not dz else A.U.shifted(a,c,dz)
        out,motion = C.trial(a,sim,cut,latch,u)
        samples.append(dict(legal=out['legal'],approach=out['approach'],motion=motion,exit=out['exit']))
    for k,v in samples[0].items():
        np.testing.assert_allclose(v[0],old[k][i,96],atol=1.e-10)
        np.testing.assert_allclose(v[1],new[k][96],atol=1.e-10)
    return dict(new,u=u,**{'check_'+k:np.stack([v[k] for v in samples]) for k in samples[0]})


def run(slot):
    slot = int(slot)
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())
    old = F.load()
    a,m,sim = L.setup(slot)
    train = [v for i in range(3) for v in C.R.B.C.samples(m,i)]
    assert len(train)==N
    optics = C.R.B.Z.E.bank()[2]
    rows = []
    with L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]):
        for i in range(slot,N,4):
            v = compare(a,m,sim,train[i],i,optics,old)
            rows.append(v)
            print(i,v['check_legal'].sum(0),flush=True)
    path = ROOT/f'part-{slot}.npz'
    np.savez_compressed(path,**{k:np.stack([d[k] for d in rows]) for k in rows[0]})
    _write(path.with_suffix('.json'),dict(plan=_hash(PLAN),data=_hash(path)))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
