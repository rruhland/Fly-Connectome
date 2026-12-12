"""Learn a short wind-up on previous solved cases, retrain the finish from it."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2133_practice_after_prefix as P
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt2134_learn_preparation')
PLAN = ROOT/'protocol.json'
BANK = ROOT/'prefix.npz'
R,H,L,W,T,K,D = P.R,P.H,P.L,P.W,P.T,P.K,P.D
J = P.DELAY


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(P.__file__),P.PLAN,R.DATA,H.U.P.PLAN,H.U.P.DATA,K.G.LIMITS]
    files.extend(H.U.P.ROOT/f'part-{j}.json' for j in range(3))
    _write(PLAN,dict(pins=W.T.G.B.A.pins(files),delay=J,
        method='For each solved example in TT2105, regress its mirrored '
        'six-command preparation relative to TT2034 on the camera and body '
        'key. Use accumulated reference displacements for targets. Clip '
        'as in TT2032. Refit the teacher finish with the same seed and '
        'budget as TT2133 from each new prefix, with exact encoder logging. '
        'This experiment uses only the first packet to condition practice. '
        'Test optimal continuation on held 12 and six separately. Keep '
        'training overlap with TT2105 explicit.',
        gate='Prefer learned preparation only with at least two more held '
        'successes vs TT2133 late, no loss on either block and no reduction '
        'in held stable solutions.'))
    model = fit()
    np.savez_compressed(BANK,**model)


def fold(t):
    s = W.M.side(t['x'])
    return np.array([s,1.,1.,1.,s])


def prefix_goals(t,limits,u):
    stride,lo,hi = limits[:,:5]
    q = np.array(t['ref'][:5])
    goals = []
    for v in u[:J]:
        q = np.clip(q+stride*v,lo,hi)
        goals.append(q)
    return np.array(goals)


def fit():
    with np.load(K.G.LIMITS) as d:
        limits = d['limits']
    optics = R.B.Z.E.bank()[2]
    source = [r for k in range(3) for r in _read(R.B.C.ROOT/str(k)/'summary.json')['rows']]
    by_id = {r['prefix']:r for r in source}
    keys,target = [],[]
    for ex in H.U.P.lessons():
        if not ex['paid']:
            continue
        r = by_id[ex['prefix']]
        p = D.read(Path(r['f']))['points'][r['point']]
        t = p['windows'][r['leg']]['ticks'][0]
        q,eta = K.predict(t['x'],optics)
        a,b = T.motion(t['ref'],limits,q,eta,np.stack([np.zeros(10),ex['z']]))
        keys.append(W.key([t],None,0))
        target.append(((prefix_goals(t,limits,b)-prefix_goals(t,limits,a))*fold(t)).ravel())
    return L.fit(np.stack(keys),np.stack(target))


def prepare(t,limits,model,optics):
    base = R.baseline(t,limits,optics)
    delta = L.infer(W.key([t],None,0),model)[0].reshape(J,5)*fold(t)
    goals = prefix_goals(t,limits,base)+delta
    stride,lo,hi = limits[:,:5]
    ref = np.array(t['ref'][:5])
    seq = []
    for goal in goals:
        rate = np.clip((np.clip(goal,lo,hi)-ref)/stride,-.8,.8)
        seq.append(rate)
        ref = np.clip(ref+stride*rate,lo,hi)
    return np.array(seq),ref


def finish(prefix,ref,limits,q,eta,z):
    result = T.motion(ref,limits,q,eta-J,z)
    return np.concatenate([np.broadcast_to(prefix,(len(result),J,5)),result[:,:32-J]],axis=1)


def run(slot):
    slot = int(slot)
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())
    a,m,sim = L.setup(slot)
    train,test = R.B.packets(m)
    optics = R.B.Z.E.bank()[2]
    with np.load(BANK) as f:
        model = dict(f)
    rows = []
    with L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]):
        for i in range(slot,49,4):
            r,p,w,c,latch = (train+test)[i]
            t = w['ticks'][0]
            q,eta = K.predict(t['x'],optics)
            prefix,ref = prepare(t,m.limits,model,optics)
            def score(z):
                return D.score(a,sim,c,latch,finish(prefix,ref,m.limits,q,eta,z))
            v = T.practice(score,*P.innovations(i))
            s,tr = R.trial(a,sim,c,latch,finish(prefix,ref,m.limits,q,eta,v['z']))
            assert s['legal'][0]==v['paid']
            np.testing.assert_allclose(tr[0,J-1,11:16],ref,atol=1.e-10)
            rows.append(dict(i=i,prefix=r['prefix'],launch=r['launch'],late=v,
                commands=prefix.tolist(),body=tr[0,:J+1,6:16].tolist()))
            print(i,r['launch'],v['paid'],flush=True)
    _write(ROOT/f'part-{slot}.json',dict(plan=_hash(PLAN),model=_hash(BANK),rows=rows))


def report():
    files = [ROOT/f'part-{j}.json' for j in range(4)]
    parts = list(map(_read,files))
    assert all(p['plan']==_hash(PLAN) and p['model']==_hash(BANK) for p in parts)
    rows = sorted([r for p in parts for r in p['rows']],key=lambda r:r['i'])
    src = P.ROOT/'summary.json'
    prev = _read(src)
    assert [r['prefix'] for r in rows]==[r['prefix'] for r in prev['rows']]
    def counts(batch):
        return [sum(r['late']['paid'] for r in batch),sum(r['late']['paid'] and r['late']['stable']>=12 for r in batch)]
    stats = {name:counts(v) for name,v in [('train',rows[:31]),('fourth',rows[31:43]),('later',rows[43:]),('all',rows)]}
    diff = np.array([np.subtract(stats[k],prev['stats'][k]['late']) for k in ('fourth','later')])
    passed = bool(diff[:,0].min()>=0 and diff[:,0].sum()>=2 and diff[:,1].sum()>=0)
    return dict(pins=W.T.G.B.A.pins(files+[PLAN,BANK,src]),rows=rows,stats=stats,passed=passed)


if __name__=='__main__':
    if sys.argv[1]=='report':
        s = report()
        _write(ROOT/'summary.json',s)
        print(s['stats'],s['passed'])
    else:
        globals()[sys.argv[1]](*sys.argv[2:])
