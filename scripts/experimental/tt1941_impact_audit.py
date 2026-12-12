"""Classify matched and later changes separately. Count every physical offer."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt1940_live_impact as L
from .tt4_transfer_trial import _hash,_read,_write

A = L.U.A
ROOT = Path('artifacts/tt1941_impact_audit')


def compare(base,other,coeff,arm):
    changes = []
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
            edits = L.program(x,coeff)
            matched = bool(k and j<len(edits) and edits[j].any() and np.array_equal(
                    L.adjust(np.array(p['actions'][t]),edits[j]),q['actions'][t]))
            pay = [r['credit'][k]['legal'] for r in (p,q)]
            changes.append(dict(i=i,launch=p['card']['id'],leg=k,j=j,matched=matched,
                paid=pay,net=int(pay[1])-int(pay[0]),total=h['returns']-g['returns'],
                contact=[A.describe(arm,r,k) for r in (p,q)]))
            break
        else:
            assert g['returns']==h['returns'] and len(g['points'])==len(h['points'])
    return changes


def report():
    data,summary,changes,net,passed = {},{},{},{},{}
    files = [Path(m.__file__) for m in (L,A,A.G,A.G.M,L.L.W)]+[Path(__file__),A.J.rotary.MODEL]
    arm = A.J.rotary.Arm()
    for role in L.ROLES:
        plan = L.ROOT/role/'protocol.json'
        files.append(plan)
        assert _read(plan)['deck']==_read(L.ROOT/'prior/protocol.json')['deck']
        with L.study(role):
            data[role],s = L.L.W.collect(L.name(role))
        pts = [p for g in data[role] for p in g['points']]
        rows = [r for p in pts for r in A.G.offers(p)]
        assert len(rows)==s['answered']
        info = [dict(paid=p['credit'][k]['legal'],eligible=L.U.eligible(w['ticks'][0]['x']),
                **A.describe(arm,p,k)) for p in pts for k,w in enumerate(p['windows']) if k]
        assert len(info)==len(rows)
        s.update(bounce=A.G.stats(rows),earned=A.grade(info),
                 eligible=A.grade([r for r in info if r['eligible']]),
                 short_interior=sum(r.get('terminal')=='own_half' and r['contact']=='inside' for r in info))
        summary[role] = s
        if role=='prior':
            continue
        changes[role] = compare(data['prior'],data[role],_read(plan)['fixed'],arm)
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
        print(k,v['stats'],v['eligible'],v['answered'],v['bounce']['multi'],v['bounce']['repeated'])
