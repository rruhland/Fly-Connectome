"""Native reissue of fixed directed corrections on archived arrivals."""
from pathlib import Path
import sys

if __name__=='__main__':
    sys.setrecursionlimit(5000)

import numpy as np
from . import tt2350_transfer_directions as D
from .tt4_transfer_trial import _hash,_read,_write

S,P = D.S,D.P
ROOT = Path('artifacts/tt2351_direction_trials')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir()
    files = [Path(__file__),D.PLAN,D.DATA,D.ROOT/'data.json']
    assert _read(files[-1])==dict(data=_hash(D.DATA),plan=_hash(D.PLAN))
    p = _read(D.PLAN)
    p['pins'].update(S.W.T.G.B.A.pins(files))
    _write(PLAN,p)


def run(slot):
    slot = int(slot)
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    with np.load(D.DATA) as f:
        data = dict(f)
    a,m,sim = S.L.setup(slot)
    drills = P.U.sources(m)
    rapid = S.cases(m)[S.N:]
    optics = P.U.D.Z.E.bank()[2]
    rows = []
    with S.L.P.T.course(a),S.L.P.S.C.NEAR.local.partner.enabled([]):
        for k in range(slot,63,3):
            if k<20:
                r,c,latch,ref,q,eta,*_ = rapid[k]
            else:
                r,_,w,c,latch = drills[k-20]
                t = w['ticks'][0]
                ref = t['ref']
                q,eta = S.P.K.predict(t['x'],optics)
            assert data['prefix'][k]==r['prefix']
            moves = np.vstack([data['start'][k],data['moves'][k].reshape(-1,10)])
            u = S.P.T.motion(ref,m.limits,q,eta,moves)
            unique,idx = np.unique(u,axis=0,return_inverse=True)
            s = S.D.score(a,sim,c,latch,unique)
            win = s['legal'].astype(bool)
            shifts = np.zeros((len(win),2),bool)
            if win.any():
                for j,dz in enumerate([-.001,.001]):
                    shifts[win,j] = S.D.score(a,sim,S.A.shifted(a,c,dz),latch,unique[win])['legal']
            rows.append(dict(k=k,win=win[idx],shifts=shifts[idx],hit=s['approach'][idx,18]>0,
                             cost=S.P.T.C.F.B.cost(s)[idx],prefix=r['prefix']))
            if k%15<3:
                print(k,len(unique),sum(win),flush=True)
    path = ROOT/f'part-{slot}.npz'
    np.savez_compressed(path,**{name:np.stack([r[name] for r in rows]) for name in rows[0]})
    _write(path.with_suffix('.json'),dict(data=_hash(path),plan=_hash(PLAN)))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
