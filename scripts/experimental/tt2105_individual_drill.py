"""Local practice instead of smoothing across different strokes after every round."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2104_depth_practice as B
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt2105_individual_drill')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'options.npz'
H,L,W,T,K,D = B.H,B.L,B.W,B.T,B.K,B.D
SEED = 21051212


def design():
    ROOT.mkdir()
    pins = _read(B.PLAN)['pins']
    pins.update(W.T.G.B.A.pins([Path(__file__),Path(B.__file__),B.PLAN,B.C.ROOT/'summary.json']))
    _write(PLAN,dict(pins=pins,seed=SEED,
        method='Same 31 public alerts, same held 12 and six. TT2090 camera-only '
        'posture and phase with 96 teacher trials individually on each of 31. '
        'Retain every successful offset separately. Reissue on all other '
        'alerts. Compare nearest successful source, most successful fixed '
        'offset, kernel ridge on paired awards, kernel ridge on cost ranks '
        'and a direct kernel fit to winners. Include unadjusted zero option '
        'in paired choices. Report union and rate excluding self examples. '
        'No TT2090 or held teacher labels consulted to construct options.',
        gate='Forward a direct rule with three legal on the fourth drill and '
        'two on TT2081 plus two stable. Reconsider movement coverage if no '
        'individual option works on at least half of held cases in aggregate.'))


def run(slot):
    slot = int(slot)
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())
    a,m,sim = L.setup(slot)
    train,_ = B.packets(m)
    optics = B.Z.E.bank()[2]
    rows = []
    with L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]):
        for i in range(slot,len(train),3):
            r,p,w,c,latch = train[i]
            t = w['ticks'][0]
            q,eta = K.predict(t['x'],optics)
            def score(z):
                u = T.motion(t['ref'],m.limits,q,eta,z)
                return D.score(a,sim,c,latch,u)
            rng = np.random.default_rng([SEED,i])
            z = rng.normal(size=(4,24,10))
            check = np.vstack([np.zeros(10),rng.normal(0,.04,(16,10))])
            row = T.practice(score,z,check)
            rows.append(dict(row,i=i,launch=r['launch'],prefix=r['prefix']))
            print(i,r['launch'],row['paid'],row['stable'],flush=True)
    _write(ROOT/f'part-{slot}.json',dict(plan=_hash(PLAN),rows=rows))


def lessons():
    parts = [_read(ROOT/f'part-{j}.json') for j in range(3)]
    assert all(p['plan']==_hash(PLAN) for p in parts)
    rows = sorted([r for p in parts for r in p['rows']],key=lambda r:r['i'])
    assert [r['i'] for r in rows]==list(range(31))
    return rows


def paired():
    rows = lessons()
    a,m,sim = L.setup(0)
    train,test = B.packets(m)
    assert [r['prefix'] for r in rows]==[v[0]['prefix'] for v in train]
    optics = B.Z.E.bank()[2]
    x = np.stack([W.key(w['ticks'][:1],None,0) for _,_,w,_,_ in train+test])
    idx = np.array([r['i'] for r in rows if r['paid']])
    z = np.array([rows[i]['z'] for i in idx])
    model = L.fit(x[idx],z)
    fitted = L.infer(x,model)
    out = []
    with L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]):
        for j,(r,p,w,c,latch) in enumerate(train+test):
            t = w['ticks'][0]
            q,eta = K.predict(t['x'],optics)
            b = np.vstack([np.zeros(10),z,fitted[j]])
            u = np.concatenate([T.motion(t['ref'],m.limits,q,eta+k,b) for k in (0,-1,1)])
            s = D.score(a,sim,c,latch,u)
            out.append(np.stack([s['legal'],T.C.F.B.cost(s),s['approach'][:,18]]).reshape(3,3,len(b)))
    np.savez_compressed(DATA,x=x,idx=idx,z=z,records=np.array(out),
        prefixes=[v[0]['prefix'] for v in train+test])
    _write(ROOT/'paired.json',dict(data=_hash(DATA),plan=_hash(PLAN)))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
