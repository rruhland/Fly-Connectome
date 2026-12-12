"""Extend early-control teacher practice to right wings and new spin games."""
from pathlib import Path
from time import process_time
from contextlib import nullcontext
import sys
import numpy as np
from . import tt1385_low_starts as B, tt1450_wing_lessons as U, tt1451_sweep_games as F
from .tt4_transfer_trial import _read,_write,_hash
P,D = B.P,U.D
ROOT = Path('artifacts/tt1473_unified_wings')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'extra.npz'


def index():
    seen = set()
    for r in _read(U.ROOT/'summary.json')['rows']:
        assert r['prefix'] not in seen
        seen.add(r['prefix'])
        src = 'mixed' if any(g=='mixed' for g,p in r['sources']) else 'earlier'
        yield dict(**{k:r[k] for k in ('f','j','k','panel','prefix','paid','family','launch')},group=src)
    for i,h in enumerate(_read(F.ROOT/'prior.json')['files']):
        f = F.ROOT/f'prior-{i:02}.json.gz'
        assert _hash(f)==h
        for j,pt in enumerate(_read(f)['points']):
            for r in D.B.point_rows(pt,i,'tt1451'):
                if not r['leg'] or r['family']=='other':
                    continue
                assert r['prefix'] not in seen
                seen.add(r['prefix'])
                yield dict(f=str(f),j=j,k=r['leg'],group='recent',
                           **{k:r[k] for k in ('panel','prefix','paid','family','launch')})


def key(r):
    return (r['f'],r['j'],r['k'])


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    rows = list(index())
    files = [Path(m.__file__) for m in (P,D,B,U,F,P.E,P.cache,D.B,B.L)]
    files += [Path(__file__),D.DATA,B.DATA,F.ROOT/'prior.json',P.V.C.L.F.CPP]
    files += [r.ROOT/'summary.json' for r in (B,D,U,F)]
    files += [Path(r['f']) for r in rows]
    known = {key(r) for r in _read(B.ROOT/'summary.json')['rows']}
    extras = [r for r in rows if r['group']!='mixed' and key(r) not in known]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        rows=rows,extras=extras,method='Collect one training cut per physical prefix at '
        'ordinary swing onset. All TT1450 wings and all earned TT1451 prior '
        'wings. Mixed has priority where previous schedules overlap. Restore '
        'TT1385 left starts and TT1430 mixed cuts. Reissue other prefixes '
        'under their original opponent, check original legal awards and separation '
        'velocity. Historical practice only. No physical snapshots for the player.'))
    print(len(rows),len(extras),flush=True)


def check(a,sim,r,pt,w,c,latch):
    z = D.score(a,sim,c,latch,D.tape(pt,w['t'])[None])
    assert z['legal'][0]==r['paid']
    d = pt['placements']['delivered'][r['k']]
    hit = d['near_contact']
    assert bool(hit)==bool(z['approach'][0,18])
    if hit:
        v = next(e['velocity'] for e in pt['events'] if e['step']>=hit['step']
                 and e.get('collider')=='learner_racket')
        np.testing.assert_allclose(z['exit'][0,2:5],v,rtol=0.,atol=1.e-7)


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    a.max_steps = 1000000
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    start = process_time()
    cuts = []
    for i,r in enumerate(p['extras']):
        k = r['panel']
        partner = F.O.S if k=='tt1451' else P.PANELS[k].S if k!=1255 else P.F.N.S
        pt = D.read(Path(r['f']))['points'][r['j']]
        w = pt['windows'][r['k']]
        with (P.T.course(a),partner.enabled(a),P.S.C.NEAR.local.partner.enabled([]),
              P.F.guard.enabled(a) if k==1255 else nullcontext()):
            end = B.L.prefix(a,pt,r['k'],0)
            c = P.cache._Cut.capture(a,D.args(w,m,0))
            check(a,sim,r,pt,w,c,P.V.table_contact(pt['events'],end))
            cuts.append(c)
        print(i,r['launch'],round(process_time()-start,2),flush=True)
    P.V.X._npz(DATA,state=[c.state for c in cuts],received=[c.received for c in cuts])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),data=_hash(DATA),cpu=process_time()-start))


def load(m):
    p,s = _read(PLAN),_read(ROOT/'summary.json')
    assert s['protocol']==_hash(PLAN) and s['data']==_hash(DATA)
    left = {key(r):c for r,c in B.load(m)}
    data = {r['prefix']:(pt,w,c,latch) for r,pt,w,c,latch in D.load(m) if r['family']!='other'}
    with np.load(DATA) as f:
        extra = {r['prefix']:(st,fl) for r,st,fl in zip(p['extras'],f['state'],f['received'],strict=True)}
    for r in p['rows']:
        if r['group']=='mixed':
            yield r,*data[r['prefix']]
            continue
        pt = D.read(Path(r['f']))['points'][r['j']]
        w = pt['windows'][r['k']]
        c = left.get(key(r))
        if c is None:
            c = P.cache._Cut(*extra[r['prefix']],D.args(w,m,0))
        yield r,pt,w,c,P.V.table_contact(pt['events'],w['t'])


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
