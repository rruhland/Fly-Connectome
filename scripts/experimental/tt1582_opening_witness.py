"""Native checks only where a pinned opening could change its issued actions."""
from contextlib import contextmanager, nullcontext
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np

from . import tt1581_opening_screen as Q, tt872_fresh_competence as E
from . import tt1255_early_transfer as F, tt1301_left_practice as H
from .tt4_transfer_trial import _hash, _read, _write

D, M, R, T = Q.D, Q.M, Q.R, Q.T
OUT = D.ROOT/'summary.json'


@contextmanager
def context(a,panel):
    if panel in (872,892):
        with patch.multiple(T.G.P,broadened=lambda _:nullcontext(),draw=E.J.T.A.DRAW),T.course(a):
            yield
    elif panel==1255:
        with F.course(a):
            yield
    else:
        partner = M.L.O.S if panel in (1366,1451) else H.S if panel in (1301,1395) else None
        with T.course(a),partner.enabled(a) if partner else nullcontext():
            yield


def validate(a,m,r,g,p,k,mem):
    w = p['windows'][k]
    case = dict(leg=k,paid=p['credit'][k]['legal'],arrival=R.O.A.receipts.arrival(
        p['events'],p['placements']['delivered'][k]))
    with context(a,r['panel']),R.S.C.NEAR.local.partner.enabled([]):
        state = R.setup(a,p,w,0)
        assert state[-1]==w['pre']
        j = w['t']
        baseline = R.O.branch(case,state[0],np.array(p['actions'][j:j+170]))
        assert baseline['legal']==case['paid']
        branches = {}
        for mode in ('prior','unusual'):
            with patch.object(m,'mode',mode):
                z = M.N.trial(a,m,state,p,case,mem,np.zeros(6),1)
            assert z['replay']['commands']==R.digest_json(z['tape'])
            assert z['packets'][:11]==w['ticks'][:11]
            branches[mode] = z
        old,new = branches.values()
        if r['first_prior'] is None:
            assert old['replay']['legal']==case['paid']
            assert old['tape'][:len(w['ticks'])]==p['actions'][j:j+len(w['ticks'])]
        change = next((j for j,(x,y) in enumerate(zip(old['tape'],new['tape'])) if x!=y),None)
        assert change==r['first_unusual']
        return dict(arrival=case['arrival'],baseline=baseline,
                    prior=old['replay'],unusual=new['replay'],first=change)


def stats(rows):
    return dict(n=len(rows),archived=sum(r['archived'] for r in rows),
                prior=sum(r['prior'] for r in rows),unusual=sum(r['unusual'] for r in rows),
                offered=sum(r['offered'] for r in rows),
                outside=sum((r['ratio'] or 0)>1. for r in rows),active=sum(r['active'] for r in rows),
                saved=sum(r['unusual'] and not r['prior'] for r in rows),
                lost=sum(r['prior'] and not r['unusual'] for r in rows))


def run(slot):
    start = process_time()
    s = _read(Q.SCREEN)
    assert s['protocol']==_hash(D.PLAN)
    for p in (s,_read(D.PLAN)):
        assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    R.S.C.worker([int(slot)])
    a = R.S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = T.motor('prior')
    rows = []
    for r in s['rows']:
        if r['skip']:
            continue
        g = _read(Path(r['f']))
        p = M.opening(g)
        old = p['credit'][0]['legal']
        witness = None
        if r['active'] or r['first_prior'] is not None:
            witness = validate(a,m,r,g,p,0,Q.memory(g))
            print(r['panel'],r['slot'],round(process_time()-start,2),flush=True)
        outcomes = {k:witness[k]['legal'] if witness else old for k in ['prior','unusual']}
        rows.append(dict(**r,**outcomes,archived=old,witness=witness))
    groups = {name:stats([r for r in rows if r['group']==name]) for name in
              ['rapid','standard','practice','reference']}
    x,y = groups['rapid'],groups['standard']
    passed = x['saved']>=2 and not x['lost'] and not y['lost'] and y['active']>0
    _write(OUT,dict(screen=_hash(Q.SCREEN),runner=_hash(Path(__file__)),groups=groups,
                    rows=rows,passed=passed,cpu=process_time()-start))
    print(groups,passed)


if __name__=='__main__':
    run(sys.argv[1])
