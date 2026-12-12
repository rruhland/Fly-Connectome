"""Audit full-stroke deployment and actual changes from the reactive opponent."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(4000)
import numpy as np
from . import tt1823_low_games as F, tt1820_rapid_failures as A
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1824_low_audit')


def shots(games,stats):
    b,low,all_rows,wide = [],[],[],[]
    fallbacks = []
    arm = A.J.rotary.Arm()
    for i,g in enumerate(games):
        assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
        for p in g['points']:
            b.extend(A.G.offers(p))
            fallbacks.extend(r['net_fallback'] for r in p['placements']['requested'] if 'net_fallback' in r)
            for r in A.Q.B.point_rows(p,i,'1823'):
                if not r['leg']:
                    continue
                x = r['onset']
                a = A.V.flight(x)
                all_rows.append(dict(r,flight=a.tolist(),**A.describe(arm,p,r['leg'])))
                if a[1]<1.:
                    low.append(r)
                    if F.eligible(x):
                        wide.append(r)
    assert len(b)==len(all_rows)==stats['answered']
    stats.update(low=A.Q.B.count(low),low_wide=A.Q.B.count(wide),net=fallbacks,
        bounce=A.G.stats(b),groups={k:A.grade([r for r in all_rows if r['family']==k])
                                  for k in ('left','right','other')})
    return all_rows


def compare(prior,fixed):
    edits = []
    index = _read(F.PLAN)['fixed']
    for i,(g,h) in enumerate(zip(prior,fixed,strict=True)):
        assert F.H.H.base.opening(g)==F.H.H.base.opening(h)
        for j,p in enumerate(h['points']):
            for k,(w,credit) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                t = w['ticks'][0]
                ok = bool(k and F.eligible(t['x']))
                assert (credit['eligibility'] or {}).get('history_action',0)==(index if ok else 0)
                if not ok:
                    continue
                start = w['t']
                prog = F.S.programs()[index-1]
                _,data = F.S.load(0)
                u, = F.S.swing(t['x'],t['ref'],data['limits'],data['coef'],prog)
                n = min(len(w['ticks']),len(u))
                np.testing.assert_array_equal(u[:n],np.array(p['actions'][start:start+n])[:,:5])
                if j>=len(g['points']):
                    continue
                q = g['points'][j]
                matched = all(v['actions']==z['actions'] for v,z in zip(
                    g['points'][:j],h['points'][:j],strict=True)) and p['shot']==q['shot'] and (
                        k<len(q['windows']) and p['actions'][:start]==q['actions'][:start])
                if matched:
                    v = q['windows'][k]
                    assert v['t']==start and v['ticks'][0]==t and w['pre']==v['pre']
                    edits.append(dict(i=i,j=j,launch=p['card']['id'],leg=k,commands=n,
                        prior=q['credit'][k]['legal'],fixed=credit['legal'],flight=A.V.flight(t['x']).tolist(),
                        delta=h['returns']-g['returns']))
    return edits


def run():
    rows,results = {},{}
    with F.study():
        for role in ['prior','fixed']:
            games,results[role] = F.J.W.collect(role)
            rows[role] = shots(games,results[role])
            if role=='prior':
                prior = games
            else:
                edits = compare(prior,games)
    net = sum(int(v['fixed'])-int(v['prior']) for v in edits)
    a,b = [results[k]['stats'] for k in ['prior','fixed']]
    passed = net>=2 and b['total']>a['total'] and b['median']>=a['median'] and all(
        not v or w for v,w in zip(a['scores'],b['scores'])) and results['fixed']['rate']>=.99
    files = [Path(m.__file__) for m in (F,F.J.W,A,A.G,F.S, F.partner)]
    files.extend([Path(__file__),F.PLAN])
    for role in ('prior','fixed'):
        files.extend([F.ROOT/f'{role}.json',F.ROOT/f'replay/{role}.json'])
    ROOT.mkdir(exist_ok=True)
    _write(ROOT/'summary.json',dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        results=results,edits=edits,net=net,passed=passed,rows=rows))
    print(edits)
    for role,s in results.items():
        print(role,s['stats'],s['low_wide'],s['answered'],s['bounce']['multi'],s['bounce']['repeated'])


if __name__=='__main__':
    run()
