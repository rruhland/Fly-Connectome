"""Verify first altered commands, follow-up changes and physical replies."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(4000)
import numpy as np
from . import tt1745_live_impulses as L
from .tt4_transfer_trial import _hash,_read,_write

A,T = L.R.Z.A,L.R.T
ROOT = Path('artifacts/tt1746_impulse_audit')


def compare(base,other,index):
    changes = []
    arm = A.F.Arm()
    for i,(g,h) in enumerate(zip(base,other,strict=True)):
        assert L.L.H.H.base.opening(g)==L.L.H.H.base.opening(h)
        for p,q in zip(g['points'],h['points']):
            if p['actions']==q['actions']:
                assert p['events']==q['events']
                continue
            assert p['shot']==q['shot']
            t = next(j for j,(a,b) in enumerate(zip(p['actions'],q['actions'])) if a!=b)
            k = max(j for j,v in enumerate(p['windows']) if v['t']<=t)
            w,v = p['windows'][k],q['windows'][k]
            j = t-w['t']
            assert w['t']==v['t'] and w['pre']==v['pre'] and w['ticks'][:j+1]==v['ticks'][:j+1]
            x = w['ticks'][0]['x']
            wing = T.D.B.family(x)
            old = np.array(p['actions'][t])
            matched = False
            if k and wing!='other' and j<10:
                edit = L.E.edits(x)[index,j]
                old[:5] = np.clip(old[:5]+edit,-.8,.8)
                matched = bool(edit.any() and np.array_equal(old,q['actions'][t]))
            pay = [r['credit'][k]['legal'] for r in (p,q)]
            changes.append(dict(i=i,launch=p['card']['id'],leg=k,j=j,side=wing,matched=matched,
                paid=pay,net=int(pay[1])-int(pay[0]),total=h['returns']-g['returns'],
                contact=[A.describe(arm,r,k) for r in (p,q)]))
            break
        else:
            assert g['returns']==h['returns'] and len(g['points'])==len(h['points'])
    return changes


def report():
    data,summary,changes,passed,net = {},{},{},{},{}
    files = [Path(m.__file__) for m in (L,A,A.B,T)]+[Path(__file__),A.F.MODEL]
    for role in L.ROLES:
        plan = L.ROOT/role/'protocol.json'
        files.append(plan)
        assert _read(plan)['deck']==_read(L.ROOT/'prior/protocol.json')['deck']
        with L.study(role):
            data[role],s = L.L.W.collect(L.name(role))
        pts = [p for g in data[role] for p in g['points']]
        rows = [r for pt in pts for r in A.B.offers(pt)]
        assert len(rows)==s['answered']
        candidates = [r for pt in pts for r in T.D.B.point_rows(pt,0,'1745') if r['leg']]
        s['bounce'] = A.B.stats(rows)
        s['wings'] = {k:T.D.B.count([r for r in candidates if r['family']==k])
                      for k in ('left','right','other')}
        summary[role] = s
        if role!='prior':
            changes[role] = compare(data['prior'],data[role],_read(plan)['fixed'])
            net[role] = sum(v['net'] for v in changes[role] if v['matched'])
            a,b = summary['prior']['stats'],s['stats']
            passed[role] = (net[role]>=2 and b['median']>=a['median'] and b['total']>a['total']
                and all(not x or y for x,y in zip(a['scores'],b['scores'])) and s['rate']>=.99)
    return dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
                summary=summary,changes=changes,net=net,passed=passed)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['net'],s['passed'])
    for k,v in s['summary'].items():
        print(k,v['stats'],v['wings'],v['answered'],v['bounce']['multi'],v['bounce']['repeated'])
