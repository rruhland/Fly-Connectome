"""Can averaging complementary optical predictions keep both sets of successes?"""
from pathlib import Path
from time import process_time
from multiprocessing import get_context
import sys
import numpy as np
from . import tt846_wing_symmetry as W
from .tt4_transfer_trial import _read,_write,_hash

A,D,U = W.A,W.D,W.U
ROOT = Path('artifacts/tt847_projection_consensus')
PLAN = ROOT/'protocol.json'
ROLES = ('original','plain','augmented','pair','trio')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    result = W.ROOT/'summary.json'
    s = _read(result)
    assert s['best'] is None
    files = [Path(__file__),Path(W.__file__),W.PLAN,result,W.L.PLAN]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT846 projection variants each improved all four panels. '
        'Ten vs eleven spoiled successes but only one in common. Test the '
        'ensemble hypothesis on these same 349 cases, not independent. '
        'Average projected and mirrored projected action drives at every '
        'instant. Separately include the earlier TT742 ordinary drive as '
        'a third expert. No training, selection by side or strength sweep. '
        'Common TT806 finish. Historical nominal rehearsal only.',
        gate='Explore native transfer if either ensemble gains >=14 net, '
        'loses <=6 with zero real paid openings lost, >=10 real lateral '
        'faults recovered, all panels net nonnegative. Prefer fewer losses '
        'then higher legal. Require fewer losses than both constituent '
        'models. Do not promote the two constituent models by themselves.'))


def blend(d):
    a,_,b,c = d
    return np.stack([(b+c)/2,(a+b+c)/3])


def run():
    for f in (PLAN,W.PLAN,W.L.PLAN):
        assert all(_hash(Path(k))==v for k,v in _read(f)['pins'].items())
    start = process_time()
    W.motor = D.Motor()
    models,_,_ = W.bank(W.motor)
    old = _read(W.ROOT/'summary.json')['rows']
    jobs = []
    for z,(r,h) in zip(old,W.cases(),strict=True):
        assert r=={k:v for k,v in z.items() if k!='grades'}
        jobs.append((h,blend(W.moves(W.motor,models,h))))
    prep = process_time()-start
    U.E.F.compiled()
    with get_context('fork').Pool(4,initializer=U.init) as pool:
        scores = pool.map(W.grade,jobs,chunksize=3)
    rows = [dict(r,grades=r['grades'][:1]+r['grades'][2:]+y) for r,(y,t) in zip(old,scores,strict=True)]
    s = A.R.stats(rows)
    panels = [A.R.stats([r for r in rows if r['panel']==n]) for n in range(4)]
    def gate(i):
        return (s['legal'][i]>=s['legal'][0]+14 and s['lost'][i]<=6 and s['lost'][i]<min(s['lost'][1:3])
                and s['lateral'][i]>=10 and not s['opening'][i]
                and all(v['legal'][i]>=v['legal'][0] for v in panels))
    ok = list(filter(gate,[3,4]))
    best = max(ok,key=lambda i:(-s['lost'][i],s['legal'][i])) if ok else None
    print(s,best)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=ROLES,stats=s,panels=panels,
        best=best,rows=rows,prep=prep,cpu=sum(t for y,t in scores)))


if __name__=='__main__':
    globals()[sys.argv[1]]()
