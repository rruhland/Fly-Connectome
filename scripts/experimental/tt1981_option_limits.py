"""Joint coverage of earlier whole strokes and late direct rate changes."""
from pathlib import Path
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt1980_fresh_paths as H
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1981_option_limits')
U,P = H.C.U,H.P
DATA = ROOT/'rates.npz'


def run(slot):
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    rows,out = [],[]
    inject = P.V.C.B.inject
    U.R.compiler.cache_clear()
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]),patch.object(
            P.V.C.B,'inject',lambda code:U.instrument(inject(code))):
        for item in H.load(m,'prior',6):
            r,pt,w,c,latch = item
            x = w['ticks'][0]['x']
            if not U.eligible(x):
                continue
            edits = np.einsum('ij,jkl->ikl',U.params(),U.basis(x))
            z,note = U.measure(a,sim,m,item,edits)
            rows.append(dict(prefix=r['prefix'],launch=r['launch'],leg=r['leg'],**note))
            out.append({k:z[k] for k in ('legal','approach','exit','landing')})
            print(len(rows),r['launch'],int(z['legal'].sum()),flush=True)
    ROOT.mkdir(exist_ok=True)
    np.savez_compressed(DATA,**{k:np.stack([v[k] for v in out]) for k in out[0]})
    paths = [Path(m.__file__) for m in (H,U,U.R,U.R.X)]+[Path(__file__),DATA,
        H.ROOT/'prior/summary.json',H.ROOT/'prior/physical.npz']
    _write(ROOT/'rates.json',dict(pins=H.W.T.G.B.A.pins(paths),rows=rows))


def report():
    files = [ROOT/'rates.json',H.L.BANK,H.J.ROOT/'summary.json',H.L.S.PLAN,Path(__file__)]
    rows = _read(H.ROOT/'prior/options.json')['rows']
    with np.load(H.ROOT/'prior/effects.npz') as d:
        y = d['legal'].astype(bool)
    with np.load(DATA) as f:
        rates = {v['prefix']:y for v,y in zip(_read(ROOT/'rates.json')['rows'],f['legal'],strict=True)}
    a = np.stack([rates.get(r['prefix'],np.repeat(v[0],37)) for r,v in zip(rows,y,strict=True)]).astype(bool)
    np.testing.assert_array_equal(a[:,0],y[:,0])
    x = np.array([r['key'] for r in rows])
    results = {}
    with np.load(H.L.BANK) as b:
        for mode in H.L.MODES:
            actor = H.L.S.Credit(b['x'],b['y'],mode)
            act,best,pay = [],[],[]
            for q,v in zip(x,y,strict=True):
                i,j = actor.choose(q)
                actor.feedback(q,i,v[i])
                act.append(i)
                best.append(j)
                pay.append(bool(v[i]))
            ok = np.array(pay)
            results[mode] = dict(act=act,ranked=int((y[np.arange(len(y)),best]&~y[:,0]).sum()),
                legal=sum(pay),saved=int((ok&~y[:,0]).sum()),lost=int((~ok&y[:,0]).sum()))
    for role in H.ROLES:
        files += [H.ROOT/role/f for f in ('summary.json','options.json','effects.npz')]
    failed = ~y[:,0]
    detail = [dict(launch=r['launch'],leg=r['leg'],kind=r['kind'],lessons=np.flatnonzero(v).tolist(),
              rates=np.flatnonzero(b).tolist(),eligible=r['prefix'] in rates)
              for r,v,b in zip(rows,y,a,strict=True) if not v[0]]
    change = a[:,27]
    return dict(pins=H.W.T.G.B.A.pins(files),detail=detail,selectors=results,attempts=len(y),
        faults=int(failed.sum()),eligible=len(rates),reward=int(change.sum()),
        saved=int((change&failed).sum()),lost=int((~change&~failed).sum()),
        lesson_cover=int((y.any(1)&failed).sum()),rate_cover=int((a.any(1)&failed).sum()),
        combined=int(((a.any(1)|y.any(1))&failed).sum()),
        combined27=int(((change|y.any(1))&failed).sum()))


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(sys.argv[2])
    else:
        s = report()
        _write(ROOT/'summary.json',s)
        print(s['detail'],s['selectors'],s['combined'])
