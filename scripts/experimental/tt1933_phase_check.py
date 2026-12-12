"""TT1745 follow-ups after the secondary TT1931 local regression result."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(4000)
import numpy as np
from . import tt1931_phase_transfer as T, tt1780_depth_cuts as C
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1933_phase_check')
PLAN = ROOT/'protocol.json'
P,B = T.P,T.B


def design():
    ROOT.mkdir()
    paths = [Path(__file__),Path(C.__file__),C.DATA,C.PLAN,C.ROOT/'summary.json',
             T.PLAN,T.ROOT/'summary.json',T.S.ROOT/'summary.json',B.BANK]
    _write(PLAN,dict(pins=B.A.pins(paths),roles=['prior','local','mean'],
        method='Apply unadjusted mirrored phase curve at +6 on every distinct TT1745 fast wing. '
        'Exclude launch or release overlap with TT1930 and TT1741. Test all with no changes '
        'to parameters. Compare to prior and weighted average. Historical isolated trials only.',
        gate='One net gain over prior, at most one displaced award, above weighted average.'))


def run():
    for p in [PLAN,T.PLAN,C.PLAN]:
        assert all(_hash(Path(k))==v for k,v in _read(p)['pins'].items())
    with np.load(B.BANK) as f:
        bank = dict(f)
    ref = _read(T.S.ROOT/'summary.json')['rows']
    seen = {k:set(bank[k])|{r[k] for r in ref} for k in ('launch','release')}
    P.S.C.worker([2])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    rows = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for r,pt,w,c,latch in C.load(m,6):
            if r['family']=='other':
                continue
            release = B.A.finger(pt['shot'])
            assert r['launch'] not in seen['launch'] and release not in seen['release']
            ticks = w['ticks'][:7]
            x,s,eta,paths = T.curves(ticks,bank)
            actions = [T.drive(ticks[6],m.limits,s,eta,path,np.zeros(10))[0] for path in paths]
            z = T.D.score(a,sim,c,latch,np.array([T.D.tape(pt,w['t']+6),*actions]))
            assert z['legal'][0]==r['paid'] and bool(z['approach'][0,18])==r['touched']
            if r['touched']:
                np.testing.assert_allclose(z['exit'][0,2:5],r['checks'][1]['exit'],rtol=0,atol=1.e-7)
            rows.append(dict(launch=r['launch'],release=release,prefix=r['prefix'],leg=r['leg'],
                             side=r['family'],legal=z['legal'].tolist()))
    result = T.stats(np.array([r['legal'] for r in rows]))
    a,b,c = result['legal']
    passed = b>max(a,c) and result['lost'][1]<=1
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,result=result,passed=passed))
    print(result,passed)


if __name__=='__main__':
    for action in sys.argv[1:]:
        globals()[action]()
