"""Train a camera-triggered additional stroke and compare the contribution of errors."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2103_drill_cuts as C
from .tt4_transfer_trial import _hash,_read,_write

H,D = C.H,C.D
L,W,T,K,Z = H.L,H.W,H.T,H.K,H.Z
ROOT = Path('artifacts/tt2104_depth_practice')
PLAN = ROOT/'protocol.json'
MODES = ['cold','carry','cold_wins','carry_wins']
SEED = 21041212


def design():
    ROOT.mkdir()
    paths = [Path(m.__file__) for m in (C,L,W,T,K,Z,D,T.C.F.B)]
    paths.extend([Path(__file__),K.DATA,L.DATA,Z.DATA,Z.PLAN,Z.ROOT/'summary.json',H.B.DATA])
    for i in range(4):
        d = C.ROOT/str(i)
        paths.extend(d/k for k in ('protocol.json','summary.json','physical.npz'))
    _write(PLAN,dict(pins=W.T.G.B.A.pins(paths),seed=SEED,modes=MODES,
        method='On optical depth alerts only, use TT2034 posture and timing. '
        'Reuse TT2051 movement prior or start from zero residuals. Five rounds '
        'of 17 native practice variations with identical noise across four '
        'conditions. Fit an additive TT2051 readout to the movement change. '
        'Compare using nearest failures when none succeeds vs no target change '
        'for that context. Train on the first three drills, hold out the entire '
        'fourth drill plus six TT2081 first-packet alerts. Other shots use the '
        'unchanged selector. One inference per arrival. No practice or teacher '
        'on held paths. Reissue one tick early and late for robustness only.',
        gate='Consider a motor for live testing after at least three legal '
        'returns on the fourth drill and two on TT2081, at least two above '
        'its own unadjusted control overall and two stable across timing. '
        'Credit carry only for more total held awards at equal budget, '
        'and failure feedback only against matched wins-only.'))


def predict(mode,key,prior,motor=None):
    z = L.infer(key,prior) if mode.startswith('carry') else np.zeros((len(key),10))
    return z if motor is None else z+L.infer(key,motor)


def learn(mode,x,prior,evaluate):
    rng = np.random.default_rng(SEED)
    start = predict(mode,x,prior)
    center = start.copy()
    records = []
    for j,scale in enumerate(L.SCALES):
        dz = rng.normal(0,scale,(len(x),8,10))
        noise = np.concatenate([np.zeros((len(x),1,10)),dz,-dz],axis=1)
        obs = evaluate(center[:,None]+noise)
        records.append(obs)
        target = L.update(center,noise,obs)
        if mode.endswith('wins'):
            target = np.where(obs[:,0].any(1,keepdims=True),target,center)
        motor = L.fit(x,target-start)
        center = predict(mode,x,prior,motor)
    return motor,np.stack(records)


def packets(m):
    data = [C.samples(m,i) for i in range(4)]
    with Z.study():
        held = [v for v in D.load(m,0) if C.alert(v[2])]
    train = data[0]+data[1]+data[2]
    test = data[3]+held
    for key in (lambda r,p:r['launch'],lambda r,p:W.L.H.A.A.finger(p['shot'])):
        assert {key(*v[:2]) for v in train}.isdisjoint(key(*v[:2]) for v in test)
    with np.load(H.B.DATA) as f:
        assert [r['launch'] for r,p,w,c,l in held]==f['launches1'].tolist()
    return train,test


def run(mode):
    assert mode in MODES
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())
    a,m,sim = L.setup(MODES.index(mode))
    train,test = packets(m)
    optics = Z.E.bank()[2]
    prior = H.B.Q.S.models()[0]
    def keys(batch):
        return np.stack([W.key(w['ticks'][:1],None,0) for _,_,w,_,_ in batch])
    x,q = keys(train),keys(test)
    def score(batch,z,shifts=(0,)):
        out = []
        for (r,p,w,c,latch),move in zip(batch,z,strict=True):
            t = w['ticks'][0]
            pose,eta = K.predict(t['x'],optics)
            u = np.concatenate([T.motion(t['ref'],m.limits,pose,eta+j,move) for j in shifts])
            s = D.score(a,sim,c,latch,u)
            out.append([s['legal'],T.C.F.B.cost(s),s['approach'][:,18]])
        out = np.array(out)
        print(mode,len(batch),out[:,0,0].sum(),flush=True)
        return out
    with L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]):
        motor,records = learn(mode,x,prior,lambda z:score(train,z))
        final = score(train,predict(mode,x,prior,motor)[:,None])
        moves = np.stack([predict(mode,q,prior),predict(mode,q,prior,motor)],axis=1)
        measured = score(test,moves,(0,-1,1)).reshape(len(test),3,3,2)
    f = ROOT/f'{mode}.npz'
    np.savez_compressed(f,**motor,q=q,records=records,final=final,measured=measured,moves=moves,
        launches=[r['launch'] for r,*_ in train+test],prefixes=[r['prefix'] for r,*_ in train+test])
    _write(f.with_suffix('.json'),dict(data=_hash(f),plan=_hash(PLAN)))


def report():
    stats = {}
    files = [PLAN]
    for mode in MODES:
        f = ROOT/f'{mode}.npz'
        files.extend([f,f.with_suffix('.json')])
        assert _read(f.with_suffix('.json'))==dict(data=_hash(f),plan=_hash(PLAN))
        with np.load(f) as d:
            y = d['measured'][:,0].astype(bool)
            if mode==MODES[0]:
                prefixes = d['prefixes']
            np.testing.assert_array_equal(d['prefixes'],prefixes)
            a,b = y[:,0].T
            x = d['records'][:,:,0]
            wins = x[:,:,0].sum(1).astype(int).tolist()+[int(d['final'][:,0].sum())]
            stats[mode] = dict(n=len(d['x']),wins=wins,held=len(y),fourth=int(b[:-6].sum()),
                original=int(a.sum()),later=int(b[-6:].sum()),total=int(b.sum()),
                saved=int((~a&b).sum()),lost=int((a&~b).sum()),stable=int(y[:,:,1].all(1).sum()),
                returned=d['launches'][-len(y):][b].tolist())
    passed = [k for k,v in stats.items() if v['fourth']>=3 and v['later']>=2
              and v['saved']-v['lost']>=2 and v['stable']>=2]
    return dict(pins=W.T.G.B.A.pins(files),stats=stats,passed=passed)


if __name__=='__main__':
    if sys.argv[1]=='report':
        s = report()
        _write(ROOT/'summary.json',s)
        print(s['stats'],s['passed'])
    else:
        globals()[sys.argv[1]](*sys.argv[2:])
