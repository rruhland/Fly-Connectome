"""Check TT1451 tapes from a fresh process outside the active game worker."""
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from . import tt1451_sweep_games as T
from .tt4_transfer_trial import _hash,_read,_write
ROOT,PLAN,W = T.ROOT,T.PLAN,T.W


def collect(role):
    module = SimpleNamespace(ROOT=ROOT,PLAN=PLAN)
    with (patch.object(T.H.H,'S',T.O.S),patch.multiple(W,ROOT=ROOT/'replay',ROLES={role:module})):
        W.witness(role)
        games = [g for i,g,f in W.roster(role)]
    receipt = ROOT/'replay'/f'{role}.json'
    v = _read(receipt)
    s = _read(ROOT/f'{role}.json')
    metrics = T.L.metrics
    m = metrics.summarize(metrics.records(games))
    print(role,s['stats'],s['coverage']['reply_rate'],m['multiple'],m['repeated'],flush=True)
    return games,dict(scores=[g['returns'] for g in games],stats=s['stats'],rate=s['coverage']['reply_rate'],
           replay=_hash(receipt),commands=v['commands'],contacts=v['contacts'],switches=m,
           report=_hash(ROOT/f'{role}.json'))


def compare(a,b):
    visits = []
    for i,(old,new) in enumerate(zip(a,b,strict=True)):
        assert T.H.H.base.opening(old)==T.H.H.base.opening(new)
        for j,pt in enumerate(new['points']):
            for k,c in enumerate(pt['credit']):
                side = (c['eligibility'] or {}).get('sweep')
                if not side:
                    continue
                w = pt['windows'][k]
                assert T.S.D.B.family(w['ticks'][0]['x'])==side
                t = w['t']+8
                baseline = None
                if j<len(old['points']):
                    prev = old['points'][j]
                    if (prev['actions'][:t]==pt['actions'][:t] and k<len(prev['credit'])
                        and prev['windows'][k]['ticks'][:9]==w['ticks'][:9]):
                        baseline = prev['credit'][k]['legal']
                visits.append(dict(i=i,j=j,k=k,side=side,baseline=baseline,paid=c['legal']))
    return visits


def run():
    src = [PLAN,Path(__file__),Path(T.__file__),Path(W.__file__),Path(T.L.metrics.__file__)]
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    a,prior = collect('prior')
    b,fixed = collect('fixed')
    visits = compare(a,b)
    print(visits)
    _write(ROOT/'summary.json',dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in src},
          prior=prior,fixed=fixed,visits=visits))


if __name__=='__main__':
    run()
