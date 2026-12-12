"""Measure sensitivity of native post-bounce forecasts to the incoming state."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2210_wide_access as V,tt2213_contact_tolerance as U
from .tt4_transfer_trial import _hash,_read,_write

H,W = U.H,U.W
ROOT = Path('artifacts/tt2217_bounce_precision')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'precision.npz'
MM = [.05,.25,.5,1.,2.,4.]
ROLES = ['exact','no_spin','camera','camera_spin','position','velocity']


def design():
    ROOT.mkdir()
    paths = [Path(__file__),Path(H.__file__),Path(H.native.__file__),Path(H.native.__file__).with_suffix('.cpp'),
             H.PLAN,H.DATA,V.ROOT/'summary.json',U.PLAN,Path(V.__file__),U.C.P.ROOT/'summary.json']
    _write(PLAN,dict(pins={**_read(H.PLAN)['pins'],**W.T.G.B.A.pins(paths)},roles=ROLES,mm=MM,
        method='Teacher-only native no-arm flight to y=-1.53 from pre-bounce '
        'onset for the earlier 49 and twelve TT2193 approaches. Compare '
        'true position, velocity, spin with one input replaced at a time. '
        'Separately change initial true ball position by either sign of a '
        'known translation. Keep velocity and spin identical. Compare with '
        'independent trajectory from actual recorded table separation. '
        'Measure height change including any sensitivity to timing of '
        'discrete table contact. The camera at onset is a public estimate '
        'and may lag physical time. No hidden inputs available in deployment.',
        gate='Investigate table phase sensitivity if a 1 mm incoming vertical '
        'offset changes crossing height by more than 2 mm in at least a '
        'quarter of the paired trials. Report lateral controls too.'))


def predict(flight,state):
    path = flight.path(*state.reshape(3,3),1,bounced=False,horizon=.65)
    j = np.searchsorted(-path[:,2],1.53)
    if j==0 or j>=len(path):
        return np.full(6,np.nan)
    a,b = path[j-1:j+1]
    v = a+(b-a)*((-1.53-a[2])/(b[2]-a[2]))
    return np.r_[v[1],v[3],v[0]*60,v[4:7]]


def variants(s,x):
    rows = np.tile(s,(len(ROLES),1))
    rows[1:3,6:] = 0.
    rows[2:4,:6] = x
    rows[4,:3] = x[:3]
    rows[5,3:6] = x[3:]
    shifts = np.array([np.eye(9)[j]*k*d/1000 for d in MM for j in range(3) for k in (-1,1)])
    return np.vstack([rows,s+shifts])


def run():
    design()
    a,m,_ = H.L.setup(0)
    train,test = H.B.packets(m)
    flight = H.native.NativeBallFlight(a)
    rows = []
    for r,p,w,c,latch in train+test+V.samples(m):
        c.restore(a)
        s = np.r_[a.ball,a.velocity,a.spin]
        packets = np.array([w['ticks'][k]['x'] for k in (0,4,6)])
        y = H.target(flight,r,p,w)[:6]
        v = np.stack([predict(flight,u) for u in variants(s,packets[0])])
        rows.append(dict(prefix=r['prefix'],s=s,x=packets,y=y,v=v))
    np.savez_compressed(DATA,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    _write(ROOT/'record.json',dict(plan=_hash(PLAN),data=_hash(DATA)))
    print('exact',np.nanmax(abs(np.stack([r['y']-r['v'][0] for r in rows])),axis=0))


if __name__=='__main__':
    run()
