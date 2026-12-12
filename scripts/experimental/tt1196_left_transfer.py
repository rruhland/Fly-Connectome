"""Historical transfer of TT1195's exploratory far-left trigger."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time

import numpy as np

from . import tt1195_lateral_readiness as L
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1196_left_transfer')
PLAN = ROOT/'protocol.json'
R,T,V = L.R,L.T,L.V
LIMIT = -.39


def enroll(paths):
    cases = []
    for name in paths:
        for j,pt in enumerate(_read(Path(name))['points']):
            for k,w in enumerate(pt['windows']):
                side = L.project(w['ticks'][0]['x'])
                if side < LIMIT:
                    cases.append(dict(t=w['t'],name=name,j=j,k=k,launch=pt['card']['id']))
    return sorted(cases,key=lambda r:r['t'])


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = _read(L.PLAN)
    files = [Path(__file__),Path(L.__file__),Path(T.cache.__file__),Path(V.H.A.O.__file__),
             L.PLAN,L.ROWS,L.ROOT/'summary.json']
    rows = [r for batch in _read(L.ROWS).values() for r in batch if r['side']<LIMIT]
    eligible = enroll(p['groups']['994'])
    chosen = []
    for case in eligible:
        if case['launch'] not in {c['launch'] for c in chosen}:
            chosen.append(case)
    assert not {c['launch'] for c in chosen}.intersection(r['launch'] for r in rows)
    pins = {str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}
    _write(PLAN,dict(pins=pins,limit=LIMIT,eligible=eligible,selected=chosen[:8],
        exploratory=L.summarize(rows),roles=L.ROLES,
        method='After the TT1195 primary failure, x < -.39 m projected at onset '
        'had four saves and no losses on the known TT957/969 responses. Freeze '
        'this post hoc trigger with no other changes. Eight TT994 prior distinct '
        'launches with shortest historical prefixes, chosen before rehearsing '
        'this intervention on them. TT994 histories previously inspected. '
        'Replay archived signed commands from launch through onset, then TT1105 '
        'with TT1106 body refresh, archived optics. Historical training only.',
        gate='Require exact controls, at least one save with no losses, and more '
        'wins than reverse for larger live assessment. Never qualify on this.'))


def run():
    p = _read(PLAN)
    for pins in [p['pins'], _read(L.PLAN)['groups']['994']]:
        assert all(_hash(Path(f))==h for f,h in pins.items())
    start = process_time()
    a = L.P.F.referee()
    agent,m = T.E.Preparation(None),R.Y.motor('early')
    rows = []
    with R.Y.course(a), V.H.S.C.NEAR.local.partner.enabled([]):
        sim = V.H.A.L.F.native.Rollout(a,1)
        for case in p['selected']:
            game = _read(Path(case['name']))
            j,k = case['j'],case['k']
            pt = game['points'][j]
            w = pt['windows'][k]
            s = w['ticks'][0]
            assert w['t']==case['t'] and L.project(s['x']) < LIMIT
            T.cache._replay(a,pt,0,w['t'],V.H.A.O.advance)
            np.testing.assert_array_equal(a.joints,s['q'])
            args = (m.actor.gain,np.array(s['q']),np.array(w['pre'][-1]['q']),
                    np.array(s['ref']),m.limits[0])
            r = L.evaluate(m,agent,R.memory(game,j,k),sim,args,pt,k)
            rows.append(r)
            print(case['launch'],r['paid'],round(process_time()-start,2),flush=True)
    s = L.summarize(rows)
    advance = s['wins'][1]>max(s['wins'][0],s['wins'][2]) and not s['lost'][1]
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,stats=s,
        advance=advance,cpu=process_time()-start))
    print(s,advance)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('actions',nargs='+',choices=('design','run'))
    for action in parser.parse_args().actions:
        globals()[action]()
