"""Transfer the learned left block to the opposing wing with a body reflection."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np

from . import tt1387_native_block as N, tt1403_protected_games as G
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1427_reflected_block')
PLAN = ROOT/'protocol.json'
M,P = N.M,N.P


def right(x):
    return x is not None and x[4]<-4.75 and x[0]+x[3]*(-1.53-x[1])/x[4]>.20


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    source = P.ROOT/'summary.json'
    rows = [r for r in _read(source)['rows'] if right(r['onset'])]
    files = [Path(m.__file__) for m in (M,N,P,G)]
    files += [Path(__file__),M.R.rotary.MODEL,source,P.PLAN,G.F.PLAN,G.BANK]
    files += [Path(r['f']) for r in rows]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        cases=rows,params=[M.STATIC,_read(G.F.PLAN)['fixed']],
        method='No new fitting. TT1405 post-hoc fast right wing screen on TT1280 '
        'historical launches. Reflect the camera readout in x and the public '
        'pan and roll axes about the forward normal of TT1065. Hold the other '
        'three joint coordinates. Compare static and TT1388 practiced low '
        'block on identical physical arrivals. Also score TT1402 protection '
        'on unreflected public packets. Early control retained before onset. '
        'Include every earlier win. Isolated native command reissue only.',
        gate='Require two net saves against prior and more wins than static, '
        'at most one lost incumbent win, with or without prior memory. '
        'Stop direct reflection if neither passes.'))


class Mirror(M.Block):
    def step(self,j,x,ref,limits):
        if x is not None:
            x = np.array(x)
            x[[0,3]] *= -1
        origin = np.zeros(5)
        origin[4] = np.pi/2-np.arctan2(*self.coeff[-2:,1][::-1])
        sign = np.array([-1.,1.,1.,1.,-1.])
        def transform(v):
            return (v[...,:5]-origin)*sign+origin
        lo,hi = map(transform,limits[1:])
        box = limits[0],np.minimum(lo,hi),np.maximum(lo,hi)
        return sign*super().step(j,x,transform(ref),box)


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    a.max_steps = 1000000
    m,arm = P.T.motor('prior'),M.R.rotary.Arm()
    with np.load(G.BANK) as data:
        bank = dict(data)
    rows = []
    for i,r in enumerate(p['cases']):
        f = ROOT/f'case-{i:02}.json.gz'
        if not f.exists():
            start = process_time()
            with patch.object(M,'Block',Mirror),patch.object(M.D,'left',right):
                trial = N.trial(a,m,arm,r,p['params'])
            _write(f,dict(protocol=_hash(PLAN),i=i,cpu=process_time()-start,**trial))
        v = _read(f)
        assert v['protocol']==_hash(PLAN) and i==v['i']
        z = v['branches'][1]['packets'][0]
        wins = G.votes(bank,z['x'],z['q'])
        y = [b['replay']['legal'] for b in v['branches']]
        y = [r['paid'],*y,y[1] if wins<3 else r['paid']]
        rows.append(dict(launch=r['launch'],leg=r['k'],panel=r['panel'],digest=_hash(f),
                         legal=y,votes=wins))
        print(i,r['launch'],wins,y,flush=True)
    y = np.array([r['legal'] for r in rows])
    counts = y.sum(0)
    lost = (y[:,:1]&~y).sum(0)
    ok = [bool(counts[k]>=counts[0]+2 and counts[k]>counts[1] and lost[k]<=1) for k in (2,3)]
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,legal=counts.tolist(),
          lost=lost.tolist(),passed=ok))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
