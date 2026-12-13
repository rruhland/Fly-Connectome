"""Does a short ordered rehearsal of old movements accelerate a new lesson?"""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2311_rapid_transfer as J
from .tt4_transfer_trial import _read,_write,_hash

S,N = J.S,J.N
ROOT = Path('artifacts/tt2312_reuse_budget')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'practice.npz'
SEED = 23121213
MODES = ['coverage','frequency','local','posture']


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),J.ROOT/'summary.json',Path(J.__file__)]
    _write(PLAN,dict(pins={**_read(J.ROOT/'summary.json')['pins'],**S.W.T.G.B.A.pins(files)},
        modes=MODES,seed=SEED,
        method='Exploratory follow-up. TT2311 held option outcomes already inspected. '
        'Only train on TT2260 transfer outcomes. Use TT2051 first, then five '
        'residuals across all three sources chosen greedily for complementary '
        'coverage or by frequency. Ignore self awards. Compare local search '
        'around TT2051 and zero residual on the same TT2034 public posture. '
        'After six initial trials perform three more batches of six, keeping '
        'the best two centers and drawing three perturbations around each. '
        'Use identical innovations. Report first 1, 6, 12, 18 and 24 probes, '
        'and stability of the final selection to +/-1 mm at onset. Repeated '
        'practice only. A real player gets one play and cannot use this teacher.',
        gate='Require at least three extra solves at six and no decline at '
        '24 or in selected paired survival versus both unaided searches. '
        'Prefer complementary over frequency only with two extra solves by '
        'six or 24 and no decline on other endpoint.'))


def rank(y,mode):
    assert y.shape==(N,3*(N+1))
    # Each lesson's own source is treated as unknown, never a success.
    v = y.copy()
    for j in range(3):
        v[np.arange(N),j*(N+1)+1+np.arange(N)] = False
    ids = [0]
    for _ in range(5):
        w = np.ones(N) if mode=='frequency' else .20**v[:,ids].sum(1)
        score = w@v
        score[ids] = -1.
        ids.append(int(np.argmax(score)))
    return ids


def initial(mode,z,idx,noise):
    if mode in ('coverage','frequency'):
        return z[idx]
    start = z[0] if mode=='local' else np.zeros(10)
    return np.vstack([start,start+noise[:5]])


def practice(start,noise,measure):
    batch = start
    history,commands,chosen = [],[],[]
    for step in range(4):
        obs = measure(batch)
        commands.extend(batch)
        history.extend(obs)
        legal,cost = np.array(history).T
        rank = np.where(legal,np.minimum(cost,-1.),cost)
        best = np.argsort(rank,kind='stable')[:2]
        chosen.append(best[0])
        if step<3:
            batch = np.repeat(np.array(commands)[best],3,axis=0)+noise[step+1]*[.72,.45,.28][step]
    return np.array(commands),np.array(history),np.array(chosen)


def load():
    d = [J.check(k) for k in S.ROLES]
    y = np.hstack([b['legal'] for b in d])
    z = np.concatenate([b['z'][:,None]+b['delta'] for b in d],1)
    order = {k:rank(y[:N],k) for k in MODES[:2]}
    return y,z,order


def innovations(i):
    return np.random.default_rng(SEED+i).normal(size=(4,6,10))


def run(slot):
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    y,z,order = load()
    a,m,sim = S.L.setup(int(slot))
    items = S.cases(m)
    rows = []
    with S.L.P.T.course(a),S.L.P.S.C.NEAR.local.partner.enabled([]):
        for i,(r,c,latch,ref,q,eta,*_) in enumerate(items[N:],N):
            def motion(actions):
                return S.P.T.motion(ref,m.limits,q,eta,actions)
            def measure(actions):
                s = S.D.score(a,sim,c,latch,motion(actions))
                return np.stack([s['legal'],S.P.T.C.F.B.cost(s)],1)
            noise = innovations(i)
            for mode in MODES:
                start = initial(mode,z[i],order.get(mode),noise[0])
                actions,results,ids = practice(start,noise,measure)
                if mode in order:
                    np.testing.assert_array_equal(results[:6,0],y[i,order[mode]])
                selected = motion(actions[ids[-1]])
                shifts = [S.D.score(a,sim,S.A.shifted(a,c,dz),latch,selected)['legal'][0]
                          for dz in [-.001,.001]]
                rows.append(dict(actions=actions,results=results,ids=ids,shifts=shifts))
    np.savez_compressed(DATA,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    s = report()
    _write(ROOT/'summary.json',s)
    print(s)


def report():
    y,z,order = load()
    with np.load(DATA) as f:
        d = {k:v.reshape(20,4,*v.shape[1:]) for k,v in f.items()}
    for t in range(20):
        i = t+N
        for j,mode in enumerate(MODES):
            noise = innovations(i)
            start = initial(mode,z[i],order.get(mode),noise[0])
            stream = iter(d['results'][t,j].reshape(4,6,2))
            actions,results,ids = practice(start,noise,lambda _:next(stream))
            np.testing.assert_allclose(actions,d['actions'][t,j],atol=1.e-11)
            np.testing.assert_array_equal(ids,d['ids'][t,j])
            assert results[ids[-1],0]==results[:,0].any()
            if mode in order:
                np.testing.assert_array_equal(results[:6,0],y[i,order[mode]])
    outcomes = {}
    for j,mode in enumerate(MODES):
        wins = d['results'][:,j,:,0].astype(bool)
        paid = wins.any(1)
        stable = d['shifts'][:,j].all(1)&paid
        outcomes[mode] = dict(curve=[int(wins[:,:k].any(1).sum()) for k in (1,6,12,18,24)],
            by_panel=[int(v.sum()) for v in np.split(paid,2)],robust=int(stable.sum()))
    def passes(k):
        a = outcomes[k]
        return all(a['curve'][1]>=b['curve'][1]+3 and a['curve'][-1]>=b['curve'][-1]
                   and a['robust']>=b['robust'] for b in [outcomes[n] for n in MODES[2:]])
    x,y0 = [np.array(outcomes[k]['curve'])[ [1,4] ] for k in MODES[:2]]
    return dict(plan=_hash(PLAN),data=_hash(DATA),order=order,outcomes=outcomes,
        passed={k:passes(k) for k in MODES[:2]},prefer_coverage=bool((x>=y0).all() and (x>=y0+2).any()))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
