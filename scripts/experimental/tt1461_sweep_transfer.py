"""Transfer the TT1460 shared sweep without additional practice."""
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import tt1460_swept_face as S, tt1303_left_windows as L
from .tt4_transfer_trial import _hash, _read, _write

D, P = S.D, S.P
ROOT = Path('artifacts/tt1461_sweep_transfer')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(S.__file__),S.PLAN,S.ROOT/'summary.json']
    for mod in (P,L):
        files.extend([Path(mod.__file__),mod.DATA,mod.PLAN,mod.ROOT/'summary.json'])
        files.extend(Path(r['f']) for r in _read(mod.ROOT/'summary.json')['rows'])
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Transfer only the primary shared TT1460 policy. Exclude each evaluation '
        'launch and fingerprint from TT1460 practice before choosing a stroke. '
        'All TT1280 and TT1303 wings, collapse identical incoming prefixes, '
        'flag prefixes already in TT1460. No refitting on these panels.',
        gate='On prefixes outside TT1460 require at least three net additional wins, '
        'at most two losses and no decline on either wing. Stop on failure.'))


def stats(rows):
    y = np.array([r['legal'] for r in rows],dtype=bool).reshape(-1,2)
    return dict(n=len(rows),legal=y.sum(0).tolist(),saved=int((~y[:,0]&y[:,1]).sum()),
                lost=int((y[:,0]&~y[:,1]).sum()))


def run(slot):
    start = process_time()
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    train = _read(S.ROOT/'summary.json')['rows']
    params = _read(S.PLAN)['params']
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m, coef = P.T.motor('prior'), S.R.Arm().coef
    sim = P.cache._env(a).engine.predict
    rows = {}
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for source in (P,L):
            for r,c in source.load(m):
                if D.B.family(r['onset'])=='other':
                    continue
                pt = D.read(Path(r['f']))['points'][r['j']]
                z = list(D.B.point_rows(pt,r['i'],str(r['panel'])))[r['k']]
                key = z['prefix']
                if key in rows:
                    continue
                release = S.A.finger(pt['shot'])
                pool = [t for t in train if t['launch']!=z['launch'] and t['release']!=release]
                pick = int(np.sum([t['legal'] for t in pool],axis=0).argmax())
                w = pt['windows'][r['k']]
                tape = D.tape(pt,w['t']+6)
                u = np.stack([tape,tape])
                x, ref = [w['ticks'][8][k] for k in ('x','ref')]
                if pick and x is not None and x[4]<-1.:
                    u[1,2:] = S.finish(x,ref,m.limits,coef,params[pick-1])[0]
                cut = P.cache._Cut(c.state,c.received,(np.zeros_like(m.actor.gain),*c.args[1:]))
                y = D.score(a,sim,cut,r['latch'],u)['legal']
                assert y[0]==r['paid']==z['paid']
                rows[key] = dict(prefix=key,panel=r['panel'],launch=z['launch'],release=release,
                    family=z['family'],prior_prefix=any(t['prefix']==key for t in train),
                    pick=pick,legal=y.tolist())
    fresh = [r for r in rows.values() if not r['prior_prefix']]
    groups = {k:stats([r for r in fresh if k=='both' or k==r['family']])
              for k in ('both','left','right')}
    b = groups['both']
    passed = b['saved']-b['lost']>=3 and b['lost']<=2 and all(
        t['saved']>=t['lost'] for t in groups.values())
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=list(rows.values()),
        groups=groups,passed=passed,cpu=process_time()-start))
    print(groups,passed)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
