"""Select and refine a shared residual by replaying it across different deep shots."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2210_wide_access as V
from .tt4_transfer_trial import _hash,_read,_write

P = V.P
B,L,W,T,K,D = P.B,P.L,P.W,P.T,P.K,P.D
ROOT = Path('artifacts/tt2211_joint_practice')
PLAN = ROOT/'protocol.json'
ROLES = ('carry','binary','cold')
SEED = 22111212
N = 31
BATCH = 24
ROUNDS = 9


def design():
    ROOT.mkdir()
    paths = [Path(m.__file__) for m in (P,B,L,W,T,K,D,V,T.C.F.B)]
    paths += [Path(__file__),P.PLAN,P.DATA,P.ROOT/'paired.json',V.ROOT/'summary.json',
              V.ROOT/'0/physical.npz',V.ROOT/'0/summary.json',V.ROOT/'0/protocol.json']
    _write(PLAN,dict(pins={**_read(P.PLAN)['pins'],**W.T.G.B.A.pins(paths)},roles=ROLES,
        seed=SEED,batch=BATCH,rounds=ROUNDS,
        method='One ten-dimensional mirrored adjustment shared by all cases, '
        'on top of TT2034 optical posture and clock. Refine a population on '
        '31 previous public-camera starts, each candidate plays every start. '
        'Count wins, break ties with average bounded cost of failed shots. '
        'Carry starts with 23 previous single-shot winners and zero. Binary '
        'uses the same start and random numbers but only counts wins. Cold '
        'starts from random proposals plus zero and keeps cost. Each round '
        'keeps four best candidates. No held results supplied to training. '
        'Compare with the fixed initial champion and direct TT2105 kernel '
        'readout. Reissue at nominal and +/-0.25 tick on earlier 12 plus '
        'six and an additional 12 disjoint TT2193 ordinary deep arrivals. '
        'All are historical development. One prediction per approach.',
        gate='Advance carry if at least 9/30, two on each group, four stable '
        'and three more total than both initial and direct. Credit earlier '
        'experience or failed-shot cost only at two more total than the '
        'respective control. Stop if shared movement does not transfer.'))


def candidates(role):
    if role=='cold':
        return np.vstack([np.zeros(10),np.random.default_rng(SEED+1).normal(size=(23,10))])
    with np.load(P.DATA) as f:
        assert np.all(f['idx']<N) and len(f['z'])==23
        return np.vstack([np.zeros(10),f['z']])


def utility(role,r):
    y,c = r[:,0],r[:,1]
    assert np.isfinite(c).all()
    return y.sum(0) if role=='binary' else y.sum(0)-np.mean((1-y)*np.clip(c/10,0,.95),axis=0)


def evolve(role,score):
    rng = np.random.default_rng(SEED)
    z = candidates(role)
    cov = np.eye(10)*.65
    records = []
    for step in range(ROUNDS):
        obs = score(z)
        values = utility(role,obs)
        idx = np.argsort(-values,kind='stable')
        elite = z[idx[:6]]
        records.append((z.copy(),obs,idx[0]))
        print(role,step,int(obs[:,0,idx[0]].sum()),flush=True)
        cov = .50*cov+.5*np.cov(elite.T)+.002*np.eye(10)
        noise = rng.normal(size=(BATCH-4,10))@np.linalg.cholesky(cov).T
        base = np.tile(elite[:4],(5,1))
        z = np.vstack([elite[:4],.55*base+.45*elite.mean(0)+noise])
    return tuple(np.stack(row) for row in zip(*records,strict=True))


def run(role):
    assert role in ROLES and all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    a,m,sim = L.setup(ROLES.index(role))
    train,test = B.packets(m)
    later = V.samples(m)
    optics = B.Z.E.bank()[2]
    assert len(train)==N and len(test)==18
    batch = train+test+later
    for key in (lambda r,p:r['launch'],lambda r,p:W.L.H.A.A.finger(p['shot'])):
        assert {key(*v[:2]) for v in later}.isdisjoint(key(*v[:2]) for v in train+test)
    starts = [w['ticks'][0] for _,_,w,_,_ in batch]
    poses = [K.predict(t['x'],optics) for t in starts]
    keys = np.stack([W.key([t],None,0) for t in starts])
    def measure(z,shifts=(0.,)):
        out = []
        for i,move in enumerate(z):
            _,_,w,c,latch = batch[i]
            q,eta = poses[i]
            u = np.concatenate([T.motion(starts[i]['ref'],m.limits,q,eta+j,move) for j in shifts])
            s = D.score(a,sim,c,latch,u)
            out.append(np.stack([s['legal'],T.C.F.B.cost(s),s['approach'][:,18]]))
        return np.array(out)
    with L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]):
        z,records,chosen = evolve(role,lambda v:measure([v]*N))
        with np.load(P.DATA) as f:
            np.testing.assert_allclose(keys[:49],f['x'])
            if role!='cold':
                np.testing.assert_array_equal(records[0,:,0],f['records'][:N,0,0,:-1])
            direct = L.infer(keys,L.fit(keys[f['idx']],f['z']))
        picked = z[np.arange(ROUNDS),chosen]
        moves = np.stack([np.broadcast_to(v,direct.shape) for v in picked[[0,-1]]]+[direct],axis=1)
        outcomes = measure(moves,(0.,-.25,.25)).reshape(len(batch),3,3,3)
        np.testing.assert_array_equal(outcomes[:N,0,0,1],records[-1,:,0,chosen[-1]])
    path = ROOT/f'{role}.npz'
    np.savez_compressed(path,z=z,records=records,chosen=chosen,moves=moves,outcomes=outcomes,
        keys=keys,prefixes=[r['prefix'] for r,*_ in batch],launches=[r['launch'] for r,*_ in batch])
    _write(path.with_suffix('.json'),dict(plan=_hash(PLAN),data=_hash(path)))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
