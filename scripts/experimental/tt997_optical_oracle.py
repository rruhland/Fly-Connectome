"""Retrospective isolation of optical projection error in direct joint movement."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt995_coached_field as B
from .tt4_transfer_trial import _read,_write,_hash

T,Y,U = B.T,B.Y,B.U
ROOT = Path('artifacts/tt997_optical_oracle')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(B.PLAN)
    files = [Path(__file__),B.PLAN,B.ROOT/'summary.json',Path(T.U.H.__file__)]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=p['pins'],jobs=p['jobs'],lessons=p['lessons'],
        method='Offline hindsight only. Hold the TT995 coached field fixed. '
        'At controls six through release change the implied crossing point, '
        'arrival time or both to that inferred from the public camera four '
        'controls later, with the four elapsed steps added back. Skip '
        'revisions without a subsequent incoming reading. Do not change '
        'the original velocities. Compare to reversing the combined revision. '
        'Never deploy hindsight. No physical contact or game event inputs. '
        'Use the TT991 archived optical stream and TT1020 practice referee.',
        gate='To pursue a causal forecast require >=5 net over the unaltered '
        'field for the combined future cue, >=4 more than reversing and '
        'at most two previously paid shots lost. Otherwise stop forecasting '
        'for this motor.'))


def revise(w,mask):
    h = w['ticks']
    ticks = list(h)
    delta = []
    for j in range(6,min(len(h)-4,21)):
        v = h[j]
        k = T.U.H.view(v['x'])
        r = T.U.H.view(h[j+4]['x'])
        if k is None or r is None or min(k[0],r[0])<0:
            continue
        d = r[:3]+np.array([4,0,0])-k[:3]
        delta.append(d)
        dt,dx,dz = d*mask
        x = np.array(v['x'])
        t = (-1.53-x[1])/x[4]
        time = dt/60.
        x[1] -= x[4]*time
        x[0] += dx-x[3]*time
        x[2] += dz-x[5]*time+4.905*time*(2*t+time)
        ticks[j] = dict(v,x=x.tolist())
    return dict(w,ticks=ticks),delta


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    t = process_time()
    m = Y.motor('early')
    a = B.insert(m.early,*B.lessons(m,p['lessons']))
    old = _read(B.ROOT/'summary.json')
    masks = np.array([[0,0,0],[1,0,0],[0,1,1],[1,1,1],[-1,-1,-1]])
    drives,deltas = [],[]
    for b in p['jobs']:
        pt = _read(Path(b['f']))['points'][b['j']]
        for c in b['cases']:
            w = pt['windows'][c['k']]
            q = [revise(w,mask) for mask in masks]
            drives.append([B.drive(a,r) for r,_ in q])
            deltas.append(np.array(q[0][1]).tolist())
    y = np.array(B.Fast.evaluate('tt991',drives,1),int)
    np.testing.assert_array_equal(y[:,0],np.array(old['result'])[:,2])
    paid = y[:,0]
    totals = y.sum(0)
    lost = paid@(1-y)
    stats = dict(totals=totals.tolist(),gains=((1-paid)@y).tolist(),losses=lost.tolist(),
        cpu=process_time()-t,advance=bool(totals[3]>=max(totals[0]+5,totals[4]+4) and lost[3]<=2))
    print(stats)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),deltas=deltas,result=y.tolist(),stats=stats))


if __name__=='__main__':
    globals()[sys.argv[1]]()
