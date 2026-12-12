"""One verified cache for all distinct earned deliveries in four mixed panels."""
from pathlib import Path
import sys
from time import process_time
from functools import lru_cache

import numpy as np
from . import tt1405_mixed_budget as B, tt1280_speed_practice as P
from . import tt1286_court_games as C, tt1355_mixed_spin as Brush
from . import tt1366_spin_games as Spin, tt1391_chop_games as Chop
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1430_mixed_cuts')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'physical.npz'
PANELS = dict(tt1286=C.S,tt1355=Brush,tt1366=Spin.S,tt1391=Chop.S)
OFFSETS = [-6,0,6]
read = lru_cache(maxsize=4)(_read)


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    src = B.ROOT/'summary.json'
    table = _read(src)
    files = [Path(m.__file__) for m in [B,P,P.cache,P.V,P.E,P.R.O,*PANELS.values()]]
    files += [Path(__file__),src,P.V.C.L.F.CPP]
    paths = {name[:6]:B.BASE/name for name in B.SOURCES}
    cases = {}
    for r in B.collapse(table['rows']):
        if not r['leg']:
            continue
        f = paths[r['panel']]/f"prior-{r['slot']:02}.json.gz"
        assert table['pins'][str(f)]==_hash(f)
        files.append(f)
        cases.setdefault((r['panel'],str(f),r['point']),[]).append(r)
    groups = [dict(panel=k,f=f,j=j,rows=v) for (k,f,j),v in cases.items()]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
          offsets=OFFSETS,groups=groups,method='Deduplicate by exact incoming bounce '
          'prefix as in TT1405. All 82 earned shots. No filtering on outcomes or '
          'vision. Replay a point once and save independent teacher cuts six '
          'controls before onset, at onset and six after. Reissue original '
          'commands and check legal awards and separation at all phases. '
          'Opaque physical states, event times and touched labels never enter '
          'the direct policy. Historical approaches only.'))


def args(w,m,offset):
    t = w['pre']+w['ticks']
    j = len(w['pre'])+offset
    return (np.zeros_like(m.actor.gain),np.array(t[j]['q']),np.array(t[j-1]['q']),
            np.array(t[j]['ref']),m.limits[0])


def tape(pt,start):
    u = np.array(pt['actions'][start:start+32])[:,:5]
    return np.pad(u,((0,32-len(u)),(0,0)))


def score(a,sim,c,latch,u):
    c.restore(a)
    with P.V.referee(latch):
        return P.E.measure(sim,c.args,u)


def piece(a,m,sim,g):
    pt = read(Path(g['f']))['points'][g['j']]
    start = 0
    rows,cuts = [],[]
    with P.T.course(a),PANELS[g['panel']].enabled(a),P.S.C.NEAR.local.partner.enabled([]):
        for r in g['rows']:
            w = pt['windows'][r['leg']]
            assert B.digest([w['pre'],w['ticks'][0]])==r['packet']
            expected = next((e['velocity'] for e in pt['events'] if e['step']>w['t']
                             and e.get('collider')=='learner_racket'),None)
            checks = []
            for off in OFFSETS:
                end = w['t']+off
                assert end>start
                P.cache._replay(a,pt,start,end,P.R.O.advance)
                start = end
                c = P.cache._Cut.capture(a,args(w,m,off))
                np.testing.assert_array_equal(c.args[1],a.joints)
                latch = P.V.table_contact(pt['events'],end)
                z = score(a,sim,c,latch,tape(pt,end)[None])
                hit = bool(z['approach'][0,18])
                v = z['exit'][0,2:5]
                checks.append(dict(latch=latch,paid=bool(z['legal'][0]),hit=hit,exit=v.tolist(),
                    error=None if expected is None else float(np.max(abs(v-expected)))))
                cuts.append(c)
            rows.append(dict(r,f=g['f'],checks=checks))
    return rows,cuts


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = P.T.motor('prior')
    sim = P.cache._env(a).engine.predict
    rows,cuts = [],[]
    start = process_time()
    for i,g in enumerate(p['groups']):
        r,c = piece(a,m,sim,g)
        rows.extend(r)
        cuts.extend(c)
        print(i,g['panel'],len(rows),round(process_time()-start,2),flush=True)
    errors = [(i,o) for i,r in enumerate(rows) for o,v in zip(OFFSETS,r['checks'])
              if v['paid']!=r['paid'] or v['hit']!=r['touched'] or (v['error'] or 0)>1.e-7]
    print('mismatches',errors)
    P.V.X._npz(DATA,state=[c.state for c in cuts],received=[c.received for c in cuts])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),fixture=_hash(DATA),
              rows=rows,errors=errors,cpu=process_time()-start))


def load(m,offset=0):
    s = _read(ROOT/'summary.json')
    assert s['protocol']==_hash(PLAN) and s['fixture']==_hash(DATA)
    assert not any(off==offset for i,off in s['errors'])
    k = OFFSETS.index(offset)
    with np.load(DATA) as data:
        states,flags = data['state'][k::len(OFFSETS)],data['received'][k::len(OFFSETS)]
    for r,st,flag in zip(s['rows'],states,flags,strict=True):
        pt = read(Path(r['f']))['points'][r['point']]
        w = pt['windows'][r['leg']]
        yield r,pt,w,P.cache._Cut(st,flag,args(w,m,offset)),r['checks'][k]['latch']


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
