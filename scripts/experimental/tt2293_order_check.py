"""Check evidence for longer memory under rearrangements of whole launches."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2292_memory_span as S
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt2293_order_check')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'orders.npz'
N = 32
SEED = 22931213


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(S.__file__),Path(S.F.L.S.__file__),S.PLAN,
             S.ROOT/'summary.json',S.F.BANK,S.F.Q.S.DATA]
    _write(PLAN,dict(pins=S.F.W.T.G.B.A.pins(files),seed=SEED,permutations=N,
        method='After TT2292, permute complete launch groups of the 142 historical '
        'approaches. Keep within-launch order. Same 32 permutations for all six '
        'selector variants. Test robustness to the order of public feedback only. '
        'No new information in the inputs. All starting memories restored for '
        'each permutation. Reconstruct chronological decisions first. Repeated '
        'orders of the same cases are dependent. No qualification or live credit.',
        gate='Call the longer span robust to order only if carry exceeds periodic '
        'resets and frozen separately in at least 24 of 32 permutations. Use the '
        'same criterion for each restricted feedback control.'))


def sequence(value,covariance,order,role,pay):
    # Exact scalar Gaussian conditioning with the TT1951 observation noise.
    # All future labels remain unread. Covariance only depends on input keys.
    idx = (2*order[:,None]+[0,1]).ravel()
    v = value[idx].copy()
    c = covariance[np.ix_(idx,idx)]
    actions = []
    for j,i in enumerate(order):
        start = 2*j
        k = int(v[start+1]>v[start]+.05)
        actions.append(k)
        won = bool(pay[i,k])
        if role in ('frozen','losses' if won else 'wins'):
            continue
        stop = 2*((j//S.SPAN+1)*S.SPAN) if role=='short' else len(v)
        future = slice(start+2,stop)
        a = start+k
        gain = c[future,a]/(.35+c[a,a])
        v[future] += gain*(float(won)-v[a])
        c[future,future] -= gain[:,None]*c[a,future]
    return np.array(actions)


def run():
    design()
    rows,x,y,n = S.F.Q.G.load()
    groups = {}
    for i,r in enumerate(rows[n:]):
        groups.setdefault(r['launch'],[]).append(i)
    rng = np.random.default_rng(SEED)
    keys = list(groups)
    orders = [np.arange(len(rows)-n)]
    for _ in range(N):
        orders.append(np.array([i for k in rng.permutation(keys) for i in groups[k]]))
    old = _read(S.ROOT/'summary.json')['results']
    actions = []
    x = x[n:]
    with np.load(S.F.BANK) as b,np.load(S.F.Q.S.DATA) as f:
        pay = np.column_stack([y[n:,0],f['legal'][:,3]]).astype(bool)
        for role in S.ROLES:
            model = S.T.Relative(b['x'],b['y'],'cold' if role=='cold' else 'online')
            k = model.kernel(x,model.x)
            value = (model.base+k@model.coef).ravel()
            cov = np.kron(model.kernel(x,x)-k@model.inv@k.T,model.share)
            a = np.stack([sequence(value,cov,p,role,pay) for p in orders])
            np.testing.assert_array_equal(a[0],old[role]['actions'])
            np.testing.assert_array_equal(a[1],S.trial(role,x[orders[1]],pay[orders[1]],b)['actions'])
            actions.append(a)
    np.savez_compressed(DATA,actions=actions,orders=orders,pay=pay,
                        launch=[r['launch'] for r in rows[n:]])
    s = report()
    _write(ROOT/'summary.json',s)
    print(s)


def report():
    with np.load(DATA) as f:
        a,p,y,launch = [f[k] for k in ('actions','orders','pay','launch')]
    assert p.shape==(N+1,142) and a.shape==(len(S.ROLES),N+1,142)
    assert np.all(np.sort(p,axis=1)==np.arange(142))
    for k in np.unique(launch):
        indices = np.flatnonzero(launch==k)
        assert np.all(np.diff(np.argsort(p[1:],axis=1)[:,indices],axis=1)==1)
    scores = y[p[None],a].sum(2)
    old = _read(S.ROOT/'summary.json')['totals']
    assert scores[:,0].tolist()==[old[k] for k in S.ROLES]
    stats = {}
    for k,vals in zip(S.ROLES,scores[:,1:],strict=True):
        delta = scores[0,1:]-vals
        stats[k] = dict(range=np.percentile(vals,[0,50,100]).tolist(),wins=int((delta>0).sum()),
                        losses=int((delta<0).sum()),mean_gain=float(delta.mean()))
    return dict(plan=_hash(PLAN),data=_hash(DATA),groups=len(np.unique(launch)),stats=stats,
                span=all(stats[k]['wins']>=24 for k in ('short','frozen')),
                complementary=all(stats[k]['wins']>=24 for k in ('wins','losses')))


if __name__=='__main__':
    run()
