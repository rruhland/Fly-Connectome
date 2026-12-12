"""Reissue TT1502 and compare only public decisions with identical histories."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import sys
from unittest.mock import patch
import numpy as np
from . import tt1502_spinning_transfer as L
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1503_spinning_audit')
W = L.F.W
ROLES = {r:SimpleNamespace(ROOT=L.ROOT,PLAN=L.PLAN) for r in ('prior','fixed')}


def witness(role):
    assert role in ROLES
    assert all(_hash(Path(f))==h for f,h in _read(L.PLAN)['pins'].items())
    with patch.multiple(W,ROOT=ROOT,ROLES=ROLES),patch.object(L.H.H,'S',L.O.S):
        W.witness(role)


def collect(role):
    with patch.multiple(W,ROOT=ROOT,ROLES=ROLES),patch.object(L.H.H,'S',L.O.S):
        games = [g for i,g,f in W.roster(role)]
    check = ROOT/f'{role}.json'
    s = _read(check)
    assert s['checker']==_hash(Path(W.__file__))
    it = iter(s['points'])
    sectors,brush = Counter(),Counter()
    for i,g in enumerate(games):
        for p in g['points']:
            v = next(it)
            assert v['source']==_hash(L.ROOT/f'{role}-{i:02}.json.gz') and v['steps']==len(p['actions'])
            for k in range(1,len(p['placements']['delivered'])):
                r = p['placements']['requested'][k]
                sectors[r['selected_sector']] += 1
                signed = (r.get('preview') or {}).get('signed_component')
                brush['special' if signed is not None else 'fallback' if 'brush' in r else 'ordinary'] += 1
    assert next(it,None) is None
    stat = L.ROOT/f'{role}.json'
    m = L.F.L.metrics
    d = _read(stat)
    return games,dict(stats=d['stats'],rate=d['coverage']['reply_rate'],answered=d['coverage']['answered'],
                      switches=m.summarize(m.records(games)),sectors=dict(sectors),brush=dict(brush),
                      replay=_hash(check),commands=s['commands'],contacts=s['contacts'],source=_hash(stat))


def compare(prior,fixed):
    with np.load(L.BANK) as f:
        bank = dict(f)
    center = _read(L.PLAN)['fixed']
    visits = []
    for i,(old,new) in enumerate(zip(prior,fixed,strict=True)):
        assert L.H.H.base.opening(old)==L.H.H.base.opening(new)
        first = True
        for j,pt in enumerate(new['points']):
            for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                t = w['ticks'][0]
                wing = L.T.D.B.family(t['x'])
                choice = 0
                if k and wing!='other':
                    choice = L.pick(bank,center,t['x'],t['q'])
                    key = L.T.A.key(t,center)
                    assert choice==L.V.choose(key,bank['x'],bank['y'],bank['stable'])[1]
                assert choice==(c['eligibility'] or {}).get('history_action',0)
                if wing=='other' or not k:
                    continue
                base = None
                if j<len(old['points']):
                    p = old['points'][j]
                    if (k<len(p['windows']) and p['shot']==pt['shot']
                        and p['actions'][:w['t']]==pt['actions'][:w['t']]
                        and p['windows'][k]['ticks'][0]==t and p['windows'][k]['pre']==w['pre']):
                        base = p['credit'][k]['legal']
                visits.append(dict(i=i,j=j,k=k,launch=pt['card']['id'],choice=choice,wing=wing,
                        prior=base,paid=c['legal'],first=first and bool(choice)))
                if choice:
                    first = False
    return visits


def report():
    a,b = collect('prior')
    c,d = collect('fixed')
    visits = compare(a,c)
    matched = [r for r in visits if r['first'] and r['prior'] is not None]
    net = sum(int(r['paid'])-int(r['prior']) for r in matched)
    old,new = b['stats'],d['stats']
    passed = (net>=2 and new['total']>old['total'] and new['median']>=old['median']
              and new['zeros']<=old['zeros'] and d['rate']>=.99)
    s = dict(protocol=_hash(L.PLAN),audit=_hash(Path(__file__)),prior=b,fixed=d,visits=visits,
             matched=len(matched),net=net,passed=passed)
    _write(ROOT/'summary.json',s)
    print(old,new,b['rate'],d['rate'],visits,net,passed)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
