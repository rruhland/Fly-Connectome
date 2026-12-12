"""Measure remaining joint authority under identical public stroke prefixes."""
from pathlib import Path
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2130_deep_observations as H
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt2131_response_window')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'pulses.npz'
B,L,W,T,K,D = H.B,H.L,H.W,H.T,H.K,H.D
OFFSETS = [4,6,8,10,12,13]
SIZES = [-.42,-.14,.14,.42]


def design():
    ROOT.mkdir()
    paths = [Path(__file__),Path(H.__file__),Path(D.P.E.__file__),H.PLAN,H.DATA,H.ROOT/'summary.json']
    _write(PLAN,dict(pins={**_read(H.PLAN)['pins'],**W.T.G.B.A.pins(paths)},offsets=OFFSETS,sizes=SIZES,
        method='Use TT2034 public pose and timing with zero offset on all 49 '
        'deep arrivals. Add single-joint three-command pulses at 6 different '
        'times, clip to the deployed command range. At each time check actual '
        'joint prefix identity and measure movement of the blade at the last '
        'full tick before first contact among all variants and the reference '
        'plane. Count oracle legal returns, including lost successes, separately '
        'for each pilot and the 31 earlier approaches. Diagnostic only.',
        gate='Test later feedback if an offset of four or more offers six '
        'or more legal outcomes on 18 including both panels.'))


def baseline(t,limits,optics):
    q,eta = K.predict(t['x'],optics)
    return T.motion(t['ref'],limits,q,eta,np.zeros(10))[0]


def variants(u):
    batch = np.broadcast_to(u,(len(OFFSETS),5,len(SIZES),32,5)).copy()
    for i,j in enumerate(OFFSETS):
        for axis in range(5):
            batch[i,axis,:,j:j+3,axis] += np.array(SIZES)[:,None]
    return np.vstack([u[None],np.clip(batch.reshape(-1,32,5),-.8,.8)])


def trial(a,sim,c,latch,moves):
    tr = np.full((len(moves),120,17),np.nan)
    call = sim.trajectories
    def instrument(*args,**kwargs):
        return call(*args,traces=tr,**kwargs)
    with patch.object(sim,'trajectories',instrument):
        s = D.score(a,sim,c,latch,moves)
    return s,tr[:,:32]


def run(slot):
    slot = int(slot)
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())
    a,m,sim = L.setup(slot)
    train,test = B.packets(m)
    optics = B.Z.E.bank()[2]
    with np.load(H.DATA) as f:
        timing = f['labels'][:,2]
    arm = W.V.R.Arm()
    records = []
    with L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]):
        for i in range(slot,49,3):
            r,p,w,c,latch = (train+test)[i]
            moves = variants(baseline(w['ticks'][0],m.limits,optics))
            s,tr = trial(a,sim,c,latch,moves)
            app = s['approach']
            hits = app[:,18]>0
            t = min(timing[i],(app[hits,0]*60).min(initial=99.))
            last = int(np.ceil(t-1.e-7)-1)
            assert last>=0 and np.isfinite(tr[:,last,:]).all()
            for j,h in zip(OFFSETS,tr[1:].reshape(len(OFFSETS),-1,32,17),strict=True):
                np.testing.assert_allclose(h[:,:j+1,6:11]-tr[:1,:j+1,6:11],0.,atol=1.e-10)
            pose = arm.pose(tr[:,last,6:11])
            records.append(dict(i=i,legal=s['legal'],approach=app,exit=s['exit'],pose=pose,last=last,
                cost=T.C.F.B.cost(s),trace=tr[0],moves=moves[0]))
    f = ROOT/f'part-{slot}.npz'
    np.savez_compressed(f,**{k:np.stack([r[k] for r in records]) for k in records[0]})
    _write(f.with_suffix('.json'),dict(plan=_hash(PLAN),data=_hash(f)))


def combine():
    parts = []
    for i in range(3):
        f = ROOT/f'part-{i}.npz'
        assert _read(f.with_suffix('.json'))==dict(plan=_hash(PLAN),data=_hash(f))
        with np.load(f) as d:
            parts.append(dict(d))
    ids = np.argsort(np.concatenate([d['i'] for d in parts]))
    np.savez_compressed(DATA,**{k:np.concatenate([d[k] for d in parts])[ids] for k in parts[0]})
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['rows'],s['passed'])


def report():
    with np.load(DATA) as d,np.load(H.U.P.DATA) as old:
        y = d['legal'].astype(bool)
        np.testing.assert_array_equal(d['i'],np.arange(49))
        np.testing.assert_array_equal(y[:,0],old['records'][:,0,0,0])
        a = y[:,1:].reshape(49,len(OFFSETS),-1)
        p = d['pose'][:,:,:3]
        dist = np.linalg.norm(p[:,1:]-p[:,:1],axis=2).reshape(a.shape)*1000
        rows = {}
        for j,k in enumerate(OFFSETS):
            good = y[:,0]|a[:,j].any(1)
            held = a[31:,j]
            rows[str(k)] = dict(train=int(good[:31].sum()),fourth=int(good[31:-6].sum()),
                later=int(good[-6:].sum()),best=int(held.sum(0).max()),
                displacing=int((~held&y[31:,:1]).any(0).sum()),
                shift=float(np.median(dist[31:,j].max(1))))
        passed = [int(k) for k,r in rows.items() if r['fourth']+r['later']>=6 and min(r['fourth'],r['later'])>0]
        return dict(plan=_hash(PLAN),data=_hash(DATA),rows=rows,passed=passed)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
