"""Give slow arrivals enough time to reach the blade from TT1430's earliest cut."""
from functools import lru_cache
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np

from . import tt1430_mixed_cuts as D
from .tt4_transfer_trial import _hash,_read,_write

P,C = D.P,D.P.V.C
ROOT = Path('artifacts/tt1432_long_cut')
LENGTH = 40


@lru_cache(maxsize=2)
def compiled(latch):
    base = C.B.inject
    def inject(src):
        body = base(src)
        assert body.count('frames * 6 + 192')==body.count('t < 32')==1
        body = body.replace('frames * 6 + 192',f'frames * 6 + {6*LENGTH}').replace('t < 32',f't < {LENGTH}')
        if latch:
            start = 'bool table_contact = false, net_crossed = false, fault = false;'
            assert body.count(start)==1
            body = body.replace(start,start.replace('= false,','= received,',1))
        return body
    marker = 'reference[j] = std::clamp(reference[j] + params[15+j]'
    rate = 'const double rate = std::clamp((target_ctrl - d->ctrl[motor])'
    def issue(src):
        body = inject(src)
        assert body.count(rate)==body.count(marker)==1
        body = body.replace(f'if (t < {LENGTH})',f'double issued[6] = {{}}; if (t < {LENGTH})')
        body = body.replace(marker,'issued[j] = std::clamp(u,-.8,.8); '+marker)
        return body.replace(rate,f'const double rate = (t < {LENGTH} && j < 5) ? issued[j] : '
                            'std::clamp((target_ctrl - d->ctrl[motor])')
    with patch.object(C.B,'inject',issue):
        return C.compiled.__wrapped__()


def measure(a,sim,c,latch,u):
    assert u.shape==(len(u),LENGTH,5) and np.isfinite(u).all()
    c.restore(a)
    fn = compiled(latch)
    with patch.multiple(C,N=LENGTH,compiled=lambda:fn):
        return P.E.measure(sim,c.args,u)


def load(m):
    s = _read(D.ROOT/'summary.json')
    assert s['protocol']==_hash(D.PLAN) and s['fixture']==_hash(D.DATA)
    with np.load(D.DATA) as data:
        states,flags = data['state'][::3],data['received'][::3]
    for r,st,flag in zip(s['rows'],states,flags,strict=True):
        pt = D.read(Path(r['f']))['points'][r['point']]
        w = pt['windows'][r['leg']]
        yield r,pt,w,P.cache._Cut(st,flag,D.args(w,m,-6)),r['checks'][0]['latch']


def run(slot):
    ROOT.mkdir(exist_ok=True)
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m = P.T.motor('prior')
    sim = P.cache._env(a).engine.predict
    rows = []
    times = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for r,pt,w,c,latch in load(m):
            start = w['t']-6
            u = np.asarray(pt['actions'][start:start+LENGTH])[:,:5]
            tape = np.pad(u,((0,LENGTH-len(u)),(0,0)))
            compiled(latch)
            t = process_time()
            z = measure(a,sim,c,latch,tape[None])
            times.append(process_time()-t)
            h = pt['placements']['delivered'][r['leg']]['near_contact']
            y = bool(z['legal'][0])
            assert y==r['paid'] and bool(z['approach'][0,18])==r['touched']
            error = None
            if h:
                ref = next(e['velocity'] for e in pt['events'] if e['step']>=h['step']
                           and e.get('collider')=='learner_racket')
                error = float(np.max(abs(z['exit'][0,2:5]-ref)))
                assert error<1.e-7
            rows.append(dict(prefix=r['prefix'],paid=y,before=r['checks'][0]['paid'],
                             touch=h['step']-start if h else None,error=error))
    files = [Path(m.__file__) for m in (D,P.V,P.E,C,C.B,C.L.F)]
    files.extend([Path(__file__),D.DATA,D.PLAN,D.ROOT/'summary.json',C.L.F.CPP])
    _write(ROOT/'summary.json',dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f)
         for f in files},rows=rows,cpu=sum(times),length=LENGTH))
    print(len(rows),sum(r['paid'] for r in rows),sum(times))


if __name__=='__main__':
    run(sys.argv[1])
