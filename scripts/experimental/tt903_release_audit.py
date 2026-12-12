"""Reconstruct unlogged TT888 slow release corrections from signed public inputs."""
from pathlib import Path
import sys
import numpy as np
from . import tt892_fresh_adjustment as C, tt900_high_exposure as H
from .tt4_transfer_trial import _read,_write,_hash

Q,B = C.Q,C.P
G = C.J.G.L
P = G.D.P
ROOT = Path('artifacts/tt903_release_audit')


def inspect(m,pt):
    ordinary,slow,extra = 0,0,[]
    for k,(c,w) in enumerate(zip(pt['credit'],pt['windows'],strict=True)):
        e = c['eligibility'] or {}
        ordinary += int(bool(e.get('adjust')))
        if not e.get('slow'):
            continue
        slow += 1
        assert not e.get('adjust')
        j,h = e.get('release'),w['ticks']
        if j is None:
            continue
        a = h[j]
        x = a['x']
        if x is None or x[4]>=-.85:
            continue
        q,prev,ref = map(np.array,(a['q'],h[j-1]['q'],a['ref']))
        d = m.free(x)
        base,_ = super(Q.Motor,m).readout(P.Memory('frozen'),x,q,prev,ref,d)
        actual,note = m.readout(P.Memory('frozen'),x,q,prev,ref,d)
        assert np.array_equal(actual,m.finish(x,q,prev,ref))
        changed = []
        for off in range(min(10,len(h)-j)):
            b = h[j+off]
            if b['x'] is not None and b['x'][4]>.85:
                break
            inputs = [np.array(v) for v in (b['q'],h[j+off-1]['q'],b['ref'])]
            def act(drive):
                return m.actor.act('optical',drive[off],*inputs,m.limits).tolist()
            u = act(actual)
            assert u==pt['actions'][w['t']+j+off]
            if act(base)!=u:
                changed.append(off)
        if note.get('adjust'):
            extra.append(dict(leg=k,j=j,paid=c['legal'],change=changed,adjust=note['adjust']))
        else:
            assert not changed
    return dict(ordinary=ordinary,slow=slow,extra=extra)


def run(n):
    ROOT.mkdir(exist_ok=True)
    m = Q.Motor(_read(C.PLAN)['rule'])
    files = [Path(r.__file__) for r in (C,Q,B,H,G,G.D,P,C.J.C)]+[Path(__file__),C.PLAN,B.PLAN,H.PLAN,Q.PRIOR]
    result = {}
    for name,group in [('practice',[B.path(i) for i in range(24)]),
        ('high',[H.path(i) for i in range(_read(H.ROOT/'summary.json')['completed'])]),
        ('fresh',[C.ROOT/f'carry-{i:02}.json.gz' for i in range(n)])]:
        rows = []
        files.extend(group)
        for i,f in enumerate(group):
            z = _read(f)
            assert z['protocol']==_hash(f.parent/'protocol.json')
            for j,pt in enumerate(z.get('points',[z.get('point')])):
                rows.append(dict(i=i,j=j,**inspect(m,pt)))
        extra = [r for a in rows for r in a['extra']]
        totals = dict(recorded=sum(r['ordinary'] for r in rows),slow=sum(r['slow'] for r in rows),
            added=len(extra),changed=sum(bool(r['change']) for r in extra))
        print(name,totals,[r for r in rows if r['i']==2 and name=='fresh'],flush=True)
        result[name] = dict(rows=rows,**totals)
    _write(ROOT/f'audit-{n}.json',dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f)
          for f in files},results=result))


if __name__=='__main__':
    run(int(sys.argv[1]))
