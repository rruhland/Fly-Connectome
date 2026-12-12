"""Can later sensing help if the remaining stroke is practiced after the actual prefix?"""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2132_delayed_stroke as S
from .tt4_transfer_trial import _hash,_read,_write

R,H,L,W,T,K,D = S.R,S.H,S.L,S.W,S.T,S.K,S.D
ROOT = Path('artifacts/tt2133_practice_after_prefix')
PLAN = ROOT/'protocol.json'
SEED = 21331212
DELAY = 6


def design():
    ROOT.mkdir()
    paths = [Path(__file__),Path(S.__file__),Path(R.__file__),R.DATA,R.PLAN,H.PLAN,H.DATA,
        S.PLAN,S.DATA,S.ROOT/'summary.json',H.U.P.DATA,H.U.P.PLAN,S.V.H.PLAN,S.V.H.ROOT/'summary.json']
    _write(PLAN,dict(pins={**_read(R.PLAN)['pins'],**W.T.G.B.A.pins(paths)},seed=SEED,delay=DELAY,
        method='Compare onset and after six neutral controls for all 49 alerts. '
        'Reoptimize the remaining TT2032 ramp with 96 matched proposals and '
        '16 stability probes. Use original camera pose and timing, actual '
        'reference at six, identical public prefix. Reproduce the earlier '
        '31 and last six teacher onset results exactly. Include TT2104 fourth '
        'block at both times for feasibility only. Test whether the late '
        'failures reflect a mismatch of practice conditions or incapacity.',
        gate='Require at least 75 percent as many late solutions as onset '
        'overall and at least half on each block to pursue this delayed action.'))


def motion(t,limits,pose,eta,z,j):
    if not j:
        return T.motion(t['ref'],limits,pose,eta,z)
    base = T.motion(t['ref'],limits,pose,eta,np.zeros(10))[0]
    stride,lo,hi = limits[:,:5]
    ref = np.array(t['ref'][:5])
    for rate in base[:j]:
        ref = np.clip(ref+stride*rate,lo,hi)
    result = T.motion(ref,limits,pose,eta-j,z)
    return np.concatenate([np.broadcast_to(base[:j],(len(result),j,5)),result[:,:32-j]],axis=1)


def innovations(i):
    if i<31:
        seed = H.U.P.SEED,i
    elif i<43:
        seed = SEED,i
    else:
        seed = S.V.H.SEED,i-43+15
    rng = np.random.default_rng(seed)
    return rng.normal(size=(4,24,10)),np.vstack([np.zeros(10),rng.normal(0,.04,(16,10))])


def run(slot):
    slot = int(slot)
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())
    a,m,sim = L.setup(slot)
    train,test = R.B.packets(m)
    optics = R.B.Z.E.bank()[2]
    old = H.U.P.lessons()
    later = _read(S.V.H.ROOT/'summary.json')['rows'][15:]
    rows = []
    with L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]):
        for i in range(slot,49,4):
            r,p,w,c,latch = (train+test)[i]
            t = w['ticks'][0]
            q,eta = K.predict(t['x'],optics)
            row = dict(i=i,prefix=r['prefix'],launch=r['launch'])
            for k,j in [('early',0),('late',DELAY)]:
                if not j and (i<31 or i>=43):
                    src = old[i] if i<31 else later[i-43]
                    assert r['prefix']==src['prefix']
                    v = src if i<31 else src['optical']
                    z = v['z']
                    check = D.score(a,sim,c,latch,motion(t,m.limits,q,eta,z,0))
                    assert check['legal'][0]==v['paid']
                    np.testing.assert_allclose(check['exit'][0,2:5],v['exit'],atol=1.e-8)
                    row[k] = v
                    continue
                def score(z):
                    u = motion(t,m.limits,q,eta,z,j)
                    return D.score(a,sim,c,latch,u)
                row[k] = T.practice(score,*innovations(i))
            rows.append(row)
            print(i,r['launch'],row['early']['paid'],row['late']['paid'],flush=True)
    _write(ROOT/f'part-{slot}.json',dict(plan=_hash(PLAN),rows=rows))


def report():
    files = [ROOT/f'part-{j}.json' for j in range(4)]
    parts = list(map(_read,files))
    assert all(p['plan']==_hash(PLAN) for p in parts)
    rows = sorted([r for p in parts for r in p['rows']],key=lambda r:r['i'])
    with np.load(H.U.P.DATA) as d:
        assert d['prefixes'].tolist()==[r['prefix'] for r in rows]
    def counts(batch):
        return {k:[sum(r[k]['paid'] for r in batch),sum(r[k]['paid'] and r[k]['stable']>=12 for r in batch)]
            for k in ('early','late')}
    stats = {name:counts(v) for name,v in [('train',rows[:31]),('fourth',rows[31:43]),('later',rows[43:]),('all',rows)]}
    passed = all(v['late'][0]>=v['early'][0]*(.75 if k=='all' else .5) for k,v in stats.items())
    return dict(pins=W.T.G.B.A.pins(files+[PLAN]),rows=rows,stats=stats,passed=passed)


if __name__=='__main__':
    if sys.argv[1]=='report':
        s = report()
        _write(ROOT/'summary.json',s)
        print(s['stats'],s['passed'])
    else:
        globals()[sys.argv[1]](*sys.argv[2:])
