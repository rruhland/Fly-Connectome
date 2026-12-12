"""One-shot timing choice and capped teacher reuse compared with random practice."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2106_depth_transfer as A
from .tt4_transfer_trial import _read,_write,_hash

P = A.P
B,L,T,K,D = P.B,P.L,P.T,P.K,P.D
ROOT = Path('artifacts/tt2107_timed_transfer')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'practice.npz'
SEED = 21071212
PHASES = (0,-1,1)


def design():
    ROOT.mkdir()
    paths = [Path(__file__),Path(A.__file__),P.PLAN,P.DATA,P.ROOT/'paired.json',A.ROOT/'summary.json']
    _write(PLAN,dict(pins=P.W.T.G.B.A.pins(paths),seed=SEED,
        method='Fit a single ridge prediction for the cost ranks of 24 strokes at '
        'three timings on 31 earlier deep alerts. Deploy only the top index. '
        'Separately let a teacher try up to 72 options in this order. Compare '
        'nominal only, shuffled order, and cold matched variations of the same '
        'camera rise with 23 new standard normal offsets and zero each at the '
        'same phases. Report first, five, 12, 24 and full coverage. Native '
        'reissue the selected direct action at nominal and +/- .25 tick. '
        'Historical transfer on the same 12 and six. No deployment retries.',
        gate='One-shot needs at least three on 12, two on six, and two stable '
        'under quarter-tick perturbations. For practice acceleration require '
        'three more solutions by five vs random and two vs shuffled, at least '
        'as many as nominal retrieval, and no loss vs cold at 24.'))


def order(x,target):
    n = len(target)
    a = target.reshape(n,-1)
    ranks = a.argsort(kind='stable').argsort(kind='stable').astype(float)
    intercept = ranks.mean(0)
    model = np.linalg.solve(L.kernel(x[:n],x[:n])+.35*np.eye(n),ranks-intercept)
    return np.argsort(intercept+L.kernel(x[n:],x[:n])@model,kind='stable')


def run():
    design()
    a,m,sim = L.setup(3)
    _,test = B.packets(m)
    optics = B.Z.E.bank()[2]
    with np.load(P.DATA) as d:
        assert [v[0]['prefix'] for v in test]==d['prefixes'][31:].tolist()
        k = order(d['x'],d['records'][:31,1,:,:-1])
        bank = np.vstack([np.zeros(10),d['z']])
        assert len(bank)==24
    rng = np.random.default_rng(SEED)
    trials = []
    with L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]):
        for (r,p,w,c,latch),pick in zip(test,k[:,0],strict=True):
            t = w['ticks'][0]
            q,eta = K.predict(t['x'],optics)
            z = np.vstack([np.zeros(10),rng.normal(size=(23,10))])
            phase,j = divmod(int(pick),24)
            def motion(offset,z):
                return T.motion(t['ref'],m.limits,q,eta+offset,z)
            u = [motion(o,z) for o in PHASES]
            u.extend(motion(PHASES[phase]+o,bank[j]) for o in (0,-.25,.25))
            s = D.score(a,sim,c,latch,np.concatenate(u))
            trials.append(s['legal'])
    np.savez_compressed(DATA,actions=k,outcomes=np.array(trials,dtype=bool))
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['stats'],s['stable'],s['direct'],s['practice'])


def report():
    with np.load(P.DATA) as d,np.load(DATA) as saved:
        y = d['records'][31:,0,:,:-1].astype(bool).reshape(18,72)
        cold = saved['outcomes'][:,:72]
        orders = {}
        for k,j in [('rank',3),('nominal',1)]:
            orders[k] = order(d['x'],d['records'][:31,1,:j,:-1])
        np.testing.assert_array_equal(orders['rank'],saved['actions'])
        np.testing.assert_array_equal(y[:,::24],cold[:,::24])
        rng = np.random.default_rng([SEED,1])
        orders['shuffle'] = np.stack([rng.permutation(72) for _ in y])
        table = {k:np.take_along_axis(y,v,axis=1) for k,v in orders.items()}
        table['cold'] = cold
        direct = saved['outcomes'][:,-3:]
        np.testing.assert_array_equal(direct[:,0],table['rank'][:,0])
        stable = int(direct.all(1).sum())
    stats = {k:[int(v[:,:n].any(1).sum()) for n in (1,5,12,24,72) if n<=v.shape[1]]
             for k,v in table.items()}
    a,b,c,d = stats.values()
    return dict(plan=_hash(PLAN),data=_hash(DATA),stats=stats,stable=stable,
        fourth=int(direct[:12,0].sum()),later=int(direct[12:,0].sum()),
        direct=bool(direct[:12,0].sum()>=3 and direct[12:,0].sum()>=2 and stable>=2),
        practice=a[1]>=max(d[1]+3,c[1]+2,b[1]) and a[3]>=d[3])


if __name__=='__main__':
    run()
