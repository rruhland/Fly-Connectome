"""Can feedback from actual joint motion guide practice after a failed attempt?"""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2322_body_grade as G
from .tt4_transfer_trial import _read,_write,_hash

B,S = G.B,G.S
F,Q,U = B.F,B.F.Q,B.U
ROOT = Path('artifacts/tt2323_feedback_practice')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    assert _read(G.ROOT/'summary.json')['body']
    files = [Path(__file__),Path(G.__file__),G.PLAN,G.DATA,G.ROOT/'summary.json',
             F.ROOT/'summary.json',F.PLAN,Q.ROOT/'summary.json',U.PLAN]
    _write(PLAN,dict(pins={**_read(G.PLAN)['pins'],**_read(F.ROOT/'summary.json')['pins'],
                           **S.W.T.G.B.A.pins(files)},modes=G.MODES,
        method='Continue TT2322 on the same historical 20 and 43. Test actual '
        'search guided by frozen learned feedback. First six options and three '
        'innovation batches identical to TT2314. Stop after first batch with '
        'any legal movement, count the first successful trial only. Subsequent '
        'choices never use simulated hit, miss distance, contact timing, '
        'departure, goal error or teacher grade. Estimate feedback after each '
        'attempt from public onset packet, reference and encoders or references '
        'alone. Use the public success bit for stopping. On a short encoder '
        'sequence use command alone. Reissue the first win under both 1 mm '
        'shifts. No trials or candidate search in a player. No extra games.',
        gate='Require at least three extra solves versus tying failed movements, '
        'two versus command and no more than two behind full TT2314 grading '
        'in each set. Separately compare to binary-trained body regression.'))


def models():
    d = B.load()
    return {mode:G.train(d,mode) for mode in G.MODES}


def predict(mode,bank,x,eta,enc,ref):
    # Inputs contain only the public optical estimate, its expected arrival,
    # the five joint angles and references already issued for this stroke.
    n = len(ref)
    def apply(name):
        features,ok = G.features(np.tile(x,(n,1)),np.full(n,eta),enc,ref,name)
        return bank[name].predict(features),ok
    values,ok = apply(mode)
    if not ok.all():
        fallback,valid = apply('command')
        assert valid.all()
        values[~ok] = fallback[~ok]
    return values,ok


def history(start,noise,measure):
    records = []
    batch = start
    for j in range(4):
        obs = measure(batch)
        records.append(dict(moves=batch,**obs))
        if np.any(obs['legal']) or j==3:
            break
        scores = np.concatenate([d['score'] for d in records])
        moves = np.vstack([d['moves'] for d in records])
        pick = np.argsort(-scores,kind='stable')[:2]
        batch = np.repeat(moves[pick],3,axis=0)+noise[j+1]*[.72,.45,.28][j]
    return {k:np.concatenate([r[k] for r in records]) for k in records[0]}


def context(k,bank,order,t,eta):
    if k<20:
        i = k+S.N
        z,noise = bank[i],Q.innovations(i)
    else:
        z = U.actions(S.W.key([t],None,0))
        noise = U.innovations(k-20)
    return Q.initial('coverage',z,order,noise[0]),noise


def run(slot):
    slot = int(slot)
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    bank = models()
    _,z,order = Q.load()
    a,m,sim = S.L.setup(slot)
    with S.X.study():
        rapid = [v for v in S.D.load(m,0) if S.W.V.flight(v[2]['ticks'][0]['x'])[1]<=S.P.LIMIT]
    cases = rapid+U.sources(m)
    assert len(cases)==63
    optics = U.D.Z.E.bank()[2]
    with np.load(F.ROOT/f'part-{slot}.npz') as old:
        initial,keys = old['raw'][:,0,:6,0],old['prefix']
    records = []
    with S.L.P.T.course(a),S.L.P.S.C.NEAR.local.partner.enabled([]):
        for k in range(slot,63,3):
            r,p,w,c,latch = cases[k]
            assert r['prefix']==keys[k//3]
            t = w['ticks'][0]
            q,eta = S.P.K.predict(t['x'],optics)
            start,noise = context(k,z,order['coverage'],t,eta)
            cache = {}
            def motion(v):
                return S.P.T.motion(t['ref'],m.limits,q,eta,v)
            def measure(v):
                key = v.tobytes()
                if key not in cache:
                    u = motion(v)
                    s,tr = S.C.R.trial(a,sim,c,latch,u)
                    ref = np.clip(t['ref'][:5]+np.cumsum(u*m.limits[0,:5],axis=1),*m.limits[1:,:5])
                    cache[key] = (s['legal'],tr[:,:,6:11].copy(),ref)
                legal,enc,ref = cache[key]
                score,ok = predict(mode,bank,t['x'],eta,enc,ref)
                return dict(legal=legal,enc=enc,ref=ref,score=score,valid=ok)
            for j,mode in enumerate(G.MODES):
                h = history(start,noise,measure)
                np.testing.assert_array_equal(h['legal'][:6],initial[k//3])
                shifts = [False,False]
                if h['legal'].any():
                    u = motion(h['moves'][np.argmax(h['legal'])])
                    shifts = [S.D.score(a,sim,S.A.shifted(a,c,dz),latch,u)['legal'][0]
                              for dz in [-.001,.001]]
                n = len(h['legal'])
                records.append(dict(**h,k=np.full(n,k),mode=np.full(n,j),shifts=np.tile(shifts,(n,1)),
                    x=np.tile(t['x'],(n,1)),eta=np.full(n,eta),prefix=np.full(n,r['prefix']),
                    onset=np.tile(t['q'][:5],(n,1))))
            print(k,flush=True)
    f = ROOT/f'part-{slot}.npz'
    np.savez_compressed(f,**{n:np.concatenate([v[n] for v in records]) for n in records[0]})
    _write(f.with_suffix('.json'),dict(data=_hash(f),plan=_hash(PLAN)))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
