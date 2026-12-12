"""Learn one common change in posture, ramp and timing on earlier optical alerts."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2083_depth_cuts as Z
from .tt4_transfer_trial import _hash,_read,_write

D,Q = Z.D,Z.J.F.Q
L,W,T,K = Q.L,Q.W,Q.T,Q.K
ROOT = Path('artifacts/tt2084_deep_block')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'training.npz'
MODES = ['learned','initial','zero']
SEED = 20841212


def design():
    ROOT.mkdir()
    paths = [Path(m.__file__) for m in (Z,Q,L,W,T,K,D,Z.J.D,T.C.F.B)]
    paths += [Path(__file__),Z.PLAN,Z.DATA,Z.ROOT/'summary.json',Z.ROOT/'paired.npz',
              L.DATA,K.DATA,Q.G.PLAN,Q.G.ROOT/'summary.json',Q.S.DATA]
    paths.extend([Q.S.PLAN,Q.S.ROOT/"summary.json"])
    for folder in [Q.S.F.ROOT/"prior"]+[Z.E.ROOT/str(j) for j in range(4)]:
        paths.extend(folder/k for k in ("protocol.json","physical.npz","summary.json"))
    for group in W.GROUPS:
        paths.extend([group.PLAN,group.DATA,group.ROOT/'summary.json'])
    _write(PLAN,dict(pins=W.T.G.B.A.pins(paths),seed=SEED,modes=MODES,
        method='Extract earlier TT2050 approaches flagged by the uncalibrated '
        'TT1781 public cue on the first packet. Reject launch or release overlap '
        'with TT2081. For each starting policy, learn one adjustment to ten '
        'stroke parameters and timing shared by all flagged approaches. Rank by '
        'legal count then average rank of teacher cost, retain six candidates. '
        'Five rounds of 24 with the same noise. Compare TT2051 plus residual '
        'with program 40 or zero on the same prior optical posture. Test once '
        'on all TT2081 online alerts, preserve original elsewhere. Compare '
        'the coverage of 61 previous alternatives. Fixed archived prefixes.',
        gate='Seek at least two legal deep returns of six for further games. '
        'Credit learned initialization only if strictly ahead of both controls.'))


def earlier(m):
    for g in W.GROUPS[:3]:
        yield from g.load(m,0)
    items = {}
    for i in range(4):
        with Z.E.study(i):
            for item in D.load(m,0):
                items[item[0]['prefix']] = item
    for r in L.A.extra()[0][:71]:
        yield items[r['prefix']]
    yield from Q.S.samples(m)


def samples(m):
    prior = list(earlier(m))
    with Z.study():
        held = list(D.load(m,0))
    assert len(prior)==346 and len(held)==20
    for key in (lambda r,p:r['launch'],lambda r,p:W.L.H.A.A.finger(p['shot'])):
        assert {key(*v[:2]) for v in prior}.isdisjoint(key(*v[:2]) for v in held)
    def detect(item):
        return (Z.J.D.Depth().estimate(item[2]['ticks'][0]['x']) or 0.)>=1.1
    return [[(i,v) for i,v in enumerate(data) if detect(v)] for data in (prior,held)]


def learn(evaluate):
    rng = np.random.default_rng(SEED)
    avg,cov = np.zeros(11),np.eye(11)
    records = []
    for j in range(5):
        z = avg+rng.normal(size=(24,11))@np.linalg.cholesky(cov).T
        if j:
            z[:6] = elite
        else:
            z[0] = 0.
        outcome = evaluate(z)
        records.append(outcome)
        legal,cost = outcome
        rank = cost.argsort(kind='stable').argsort(kind='stable')
        order = np.lexsort((rank.mean(0),-legal.sum(0)))
        elite = z[order[:6]]
        avg = elite.mean(0)
        cov = .3*cov+.7*np.cov(elite.T)+.001*np.eye(11)
    return elite[0],np.stack(records)


def run():
    design()
    a,m,sim = L.setup(0)
    train,held = samples(m)
    print('alerts',len(train),len(held),flush=True)
    optics = Z.E.bank()[2]
    model = Q.S.models()[0]
    initial = L.get_base()[1]
    data = {}
    for i,batch in enumerate((train,held)):
        data[f'indices{i}'] = np.array([k for k,v in batch])
        data[f'launches{i}'] = np.array([v[0]['launch'] for k,v in batch])
    with L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]):
        for mode in MODES:
            def score(batch,z):
                results = []
                for _,(r,p,w,c,latch) in batch:
                    t = w['ticks'][0]
                    q,eta = K.predict(t['x'],optics)
                    key = W.key([t],None,0)
                    base = dict(learned=L.infer(key,model)[0],initial=initial,zero=np.zeros(10))[mode]
                    # Advance or delay the ramp relative to the optical clock.
                    u = np.concatenate([T.motion(t['ref'],m.limits,q,eta+2*v[10],base+v[:10]) for v in z])
                    s = D.score(a,sim,c,latch,u)
                    results.append([s['legal'],T.C.F.B.cost(s)])
                return np.array(results).transpose(1,0,2)
            z,history = learn(lambda z:score(train,z))
            test = score(held,np.stack([np.zeros(11),z]))
            data.update({mode:z,mode+'_history':history,mode+'_test':test})
            print(mode,history[:,0].sum(1).max(1),test[0].sum(0),flush=True)
    np.savez_compressed(DATA,**data)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s)


def report():
    with np.load(DATA) as f,np.load(Z.ROOT/'paired.npz') as b:
        idx = f['indices1']
        assert len(idx)==6
        y = b['legal'][idx].astype(bool)
        assert not y[:,0].any()
        results = {}
        for mode in MODES:
            h = f[mode+'_history'][:,0]
            outcomes = f[mode+'_test'][0].astype(bool)
            results[mode] = dict(train=int(h[0,:,0].sum()),best=h.sum(1).max(1).astype(int).tolist(),
                before=int(outcomes[:,0].sum()),after=int(outcomes[:,1].sum()),
                saved=f['launches1'][outcomes[:,1]].tolist())
        values = [r['after'] for r in results.values()]
        return dict(plan=_hash(PLAN),data=_hash(DATA),prior=f['launches0'].tolist(),held=f['launches1'].tolist(),
            earlier_coverage=int(y[:,1:].any(1).sum()),earlier_best=int(y[:,1:].sum(0).max()),
            results=results,passed=[k for k,r in results.items() if r['after']>=2],
            advantage=values[0]>=2 and values[0]>max(values[1:]))


if __name__=='__main__':
    run()
