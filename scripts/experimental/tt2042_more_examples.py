"""Compare identical movement policy before and after another block of practice."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2041_expand_practice as E
from .tt4_transfer_trial import _hash,_read,_write

H,W,S = E.H,E.W,E.R.S
ROOT = Path('artifacts/tt2042_more_examples')
SPLIT = 87


def paths():
    parts = [E.ROOT/str(i)/f for i in range(4) for f in
             ('protocol.json','physical.npz','summary.json','paired.npz','paired.json')]
    return [Path(__file__),E.PLAN,Path(S.__file__),H.ROOT/'summary.json']+parts


def extra():
    records = {}
    for slot in range(4):
        folder = E.ROOT/str(slot)
        p = _read(folder/'protocol.json')
        s = _read(folder/'summary.json')
        digest = _read(folder/'paired.json')
        assert p['parent']==_hash(E.PLAN) and s['protocol']==_hash(folder/'protocol.json')
        assert s['fixture']==_hash(folder/'physical.npz') and not s['errors']
        assert digest['cuts']==_hash(folder/'summary.json') and digest['data']==_hash(folder/'paired.npz')
        with np.load(folder/'paired.npz') as f:
            for r,q,y in zip(s['rows'],f['x'],f['legal'],strict=True):
                assert r['prefix'] not in records and y[0]==r['paid']
                records[r['prefix']] = (r,q,y)
    groups = _read(E.PLAN)['groups']
    order = [r['prefix'] for g in groups for r in g['rows']]
    assert len(records)==len(order)
    rows,x,y = zip(*(records[k] for k in order))
    return list(rows),np.array(x),np.asarray(y,bool)


def load():
    new,q,z = extra()
    rows,x,y,moves,_ = H.load()
    y = np.hstack([y,moves])
    cut = next(i for i,r in enumerate(new) if r['panel']=='1823')
    assert all(r['panel']=='1823' for r in new[cut:])
    assert not {r['launch'] for r in new[:cut]}&{r['launch'] for r in new[cut:]}
    assert not {r['release'] for r in new[:cut]}&{r['release'] for r in new[cut:]}
    n = W.N+cut
    visits = rows[:W.N]+new[:cut]+rows[W.N:]+new[cut:]
    assert len({r['prefix'] for r in visits})==len(visits)
    return visits,np.vstack([x[:W.N],q[:cut],x[W.N:],q[cut:]]),np.vstack(
        [y[:W.N],z[:cut],y[W.N:],z[cut:]]),n


def grade(y,actions,best):
    paid = y[np.arange(len(y)),actions]
    ranked = y[np.arange(len(y)),best]
    return dict(total=int(paid.sum()),saved=int((paid&~y[:,0]).sum()),
        lost=int((~paid&y[:,0]).sum()),ranked=int((ranked&~y[:,0]).sum()),
        possible=int(y.any(1).sum()),n=len(y),changed=int(np.count_nonzero(actions)))


def evaluate(actor,x,y,n):
    actions,best = [],[]
    for q,v in zip(x[n:],y[n:],strict=True):
        k,b = actor.choose(q)
        actions.append(k)
        best.append(b)
        actor.feedback(q,k,v[k])
    check = {k:grade(y[n:][s],actions[s],best[s]) for k,s in [
        ('main',slice(SPLIT)),('extra',slice(SPLIT,None)),('all',slice(None))]}
    return dict(actions=actions,best=best,**check)


def report():
    rows,x,y,n = load()
    result = {}
    for key,size in [('old',W.N),('expanded',n)]:
        result[key] = {k:evaluate(S.Credit(x[:size],y[:size],k),x,y,n) for k in S.MODES}
    a,b = result.values()
    assert a['online']['actions'][:SPLIT]==_read(H.ROOT/'summary.json')['results']['online']['actions']
    on = b['online']
    passed = (on['main']['total']>=61 and on['extra']['total']>=a['online']['extra']['total']
        and on['all']['total']>=b['frozen']['all']['total']
        and all(on['all']['total']>b[k]['all']['total'] for k in ('cold','shuffled','prior')))
    return dict(pins=W.T.G.B.A.pins(paths()),n=n,passed=passed,results=result)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['passed'])
    for k,v in s['results'].items():
        for mode,r in v.items():
            print(k,mode,r['main']['total'],r['extra']['total'],r['all'])
