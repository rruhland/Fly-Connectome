"""Can the movement learned for slow approaches also serve early and lateral arrivals?"""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt767_slow_live as L
from .tt4_transfer_trial import _read,_write,_hash

D,U = L.D,L.D.U
ROOT = Path('artifacts/tt770_field_transfer')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    D.check()
    src = L.ROOT/'summary.json'
    assert _read(src)['stats']['advance']
    files = [Path(__file__),Path(D.__file__),Path(L.__file__),D.PLAN,D.BANK,L.PLAN,src]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Preserve TT766 readout and training weights. Test all fast (<8.5 ticks) '
        'or wide (>29 cm) public +6 observations excluded from slow treatment (<=12.2). '
        'Historical TT754/756 timings and outcomes examined. Compare native fixed labels, '
        'nominal TT754 and TT766 with release at first forecast <=6.5 ticks starting '
        'immediately at +6, instead of waiting for +10 eligibility. Preserve signed vertical '
        'correction. Given TT766 was only trained on earlier demos, no new labels. '
        'Rehearse in TT670/656 on identical archived approaches.',
        gate='Test native on a group only if +3 net vs unchanged with <=2 losses and '
        'no net loss on either panel, at least 85% native agreement of original and no '
        'net opening loss. Evaluate fast, wide, union. No tuning if rejected.'))


def release(w):
    return next(j for j in range(6,21) if j==20 or D.remaining(w['ticks'][j]['x'])<=6.5)


def cases():
    for name,folder in D.SOURCES.items():
        for i in range(24):
            for j,pt in enumerate(_read(folder/f'frozen-{i:02}.json.gz')['points']):
                for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                    x = w['ticks'][6]['x']
                    t = D.remaining(x)
                    wide = abs(x[0]+t*x[3]/60.)>.29
                    if t<=12.2 and (wide or t<8.5):
                        a = dict(panel=name,i=i,j=j,k=k,paid=c['legal'],first=not k and pt['opening_count']==0,
                                 wide=wide,fast=t<8.5,union=True)
                        yield a,w,pt['actions'][w['t']:w['t']+10]


def measure(rows):
    y = np.array([r['grades'] for r in rows])[:,:,1].astype(bool)
    a,b = y.T
    first = np.array([r['first'] for r in rows])
    ok = np.array([r['paid'] for r in rows])
    return dict(n=len(rows),actual=int(ok.sum()),agree=int(sum(a==ok)),legal=y.sum(0).tolist(),
                gain=int(sum(~a&b)),loss=int(sum(a&~b)),opening=y[first].sum(0).tolist())


def run():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    D.check()
    U.E.F.compiled()
    U.init()
    m = D.Field()
    start = process_time()
    with patch.object(D,'release',release):
        rows = [dict(c,release=release(w),grades=D.trial(m,w,tape)[[0,3]].tolist()) for c,w,tape in cases()]
    stats = {}
    for group in ('wide','fast','union'):
        sub = [r for r in rows if r[group]]
        a = measure(sub)
        a['panels'] = {k:measure([r for r in sub if r['panel']==k]) for k in D.SOURCES}
        a['advance'] = (a['gain']-a['loss']>=3 and a['loss']<=2 and a['agree']>=.85*a['n']
                        and a['opening'][1]>=a['opening'][0]
                        and all(b['gain']>=b['loss'] for b in a['panels'].values()))
        stats[group] = a
        print(group,{k:v for k,v in a.items() if k!='panels'})
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,stats=stats,cpu=process_time()-start))


if __name__=='__main__':
    {'design':design,'run':run}[sys.argv[1]]()
