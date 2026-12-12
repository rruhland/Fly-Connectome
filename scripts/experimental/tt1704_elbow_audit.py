"""Reissue checks and a causal prefix comparison for each new rapid streak."""
from pathlib import Path
import numpy as np
from . import tt1703_live_elbow as L, tt1544_bounce_pressure as B, tt1065_rotary_transfer as F
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1704_elbow_audit')
T = L.T


def describe(arm,p,k):
    d,w = p['placements']['delivered'][k],p['windows'][k]
    h = d['near_contact']
    if h is None:
        return None
    j = h['step']-w['t']-1
    if j>=len(w['ticks']) or j<=0:
        return None
    q = np.array(w['ticks'][j]['q'][:5])
    v = 60.*(q-w['ticks'][j-1]['q'][:5])
    n = arm.pose(q[None])[0,3:]
    if n[1]<0:
        n = -n
    parts = (n@arm.tangent(q)[:3])*v
    return dict(j=j,parts=parts.tolist(),forward=float(sum(parts)),
                elbow=float(v[2]),paired=float(sum(parts[1:3])))


def changes(prior,fixed):
    arm = F.Arm()
    out = []
    for i,(a,b) in enumerate(zip(prior,fixed,strict=True)):
        assert L.H.H.base.opening(a)==L.H.H.base.opening(b)
        for p,q in zip(a['points'],b['points']):
            if p['actions']==q['actions']:
                assert p['events']==q['events']
                continue
            assert p['shot']==q['shot']
            t = next(l for l,(x,y) in enumerate(zip(p['actions'],q['actions'])) if x!=y)
            k = max(l for l,w in enumerate(p['windows']) if w['t']<=t)
            w,v = p['windows'][k],q['windows'][k]
            j = t-w['t']
            assert w['t']==v['t'] and w['pre']==v['pre'] and w['ticks'][:j+1]==v['ticks'][:j+1]
            old = np.array(p['actions'][t])
            x = w['ticks'][0]['x']
            wing = T.D.B.family(x)
            matched = False
            if k and wing!='other' and 6<=j<38:
                mod = T.pulses(x)[4,j-6,2]
                old[2] = np.clip(old[2]+mod,-.8,.8)
                matched = bool(mod and np.array_equal(old,q['actions'][t]))
            paid = [r['credit'][k]['legal'] for r in (p,q)]
            out.append(dict(i=i,launch=p['card']['id'],leg=k,wing=wing,tick=j,matched=matched,
                    paid=paid,net=int(paid[1])-int(paid[0]),total=b['returns']-a['returns'],
                    contact=[describe(arm,r,k) for r in (p,q)]))
            break
        else:
            assert a['returns']==b['returns'] and len(a['points'])==len(b['points'])
    return out


def report():
    with L.study():
        g,s = {},{}
        for k in ('prior','fixed'):
            g[k],s[k] = L.W.collect(k)
            pts = [p for game in g[k] for p in game['points']]
            rows = [v for p in pts for v in B.offers(p)]
            assert len(rows)==s[k]['answered']
            s[k]['bounce'] = B.stats(rows)
            rr = [v for p in pts for v in T.D.B.point_rows(p,0,'1703') if v['leg']]
            s[k]['wings'] = {side:T.D.B.count([r for r in rr if r['family']==side])
                             for side in ('left','right','other')}
    edits = changes(g['prior'],g['fixed'])
    net = sum(e['net'] for e in edits if e['matched'])
    a,b = (s[k]['stats'] for k in ('prior','fixed'))
    ok = (net>=2 and b['median']>=a['median'] and b['total']>a['total'] and
          all(not x or y for x,y in zip(a['scores'],b['scores'])) and s['fixed']['rate']>=.99)
    files = [Path(m.__file__) for m in (L,T,L.W,B,F)]+[Path(__file__),F.MODEL,L.PLAN]
    return dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
                summary=s,changes=edits,net=net,passed=ok)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['net'],s['passed'])
    for k,v in s['summary'].items():
        print(k,v['stats'],v['wings'],v['answered'],v['bounce']['multi'],v['bounce']['repeated'])
