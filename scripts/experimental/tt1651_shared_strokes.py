"""Learn complementary strokes over many different failures per practice batch."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt1650_side_evidence as S, tt1631_posture_practice as H
from .tt4_transfer_trial import _hash,_read,_write
U,D,P,V,E = S.U,S.D,S.P,S.V,H.E
ROOT = Path('artifacts/tt1651_shared_strokes')
PLAN = ROOT/'protocol.json'
ROLES = ['prior','online','frozen','cold','shuffled','greedy']


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(S.__file__),Path(H.__file__),Path(E.__file__),
             H.PLAN,E.PLAN,E.ROOT/'summary.json',S.PLAN,S.ROOT/'summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        seed=16511212,roles=ROLES,method='Train four postural offsets in sequence. '
        'For each practice on all 46 earlier faults with the TT1630 learned '
        'equilibrium at control six. Downweight previously covered faults by 80 percent. '
        'Optimize for award count with small dense departure tie break. Compare four '
        'offsets to first four TT1631 random offsets and no offset. Train TT1602 '
        'choice on the 97 mixed and TT1502 approaches. Compare with frozen, cold, '
        'shuffled contexts and greedy. Carry chosen rewards through TT1543 then '
        'TT1605 isolated historical arrivals. No forecast or intervention at test '
        'except public camera and joint readings, no full rally claim.',
        gate='Require six or more held faults with a solution, at least two more '
        'than random offsets. For policy test require at least two net returns, '
        'at most one lost win, no decline vs frozen and beat cold and shuffled.'))


def samples(m):
    yield from U.cases(m)
    for t in S.B.load(m,6):
        yield ('1605',*t)


def optimize(evaluate,rng,n):
    strokes,history = [],[]
    covered = np.zeros(n,bool)
    for k in range(4):
        w = np.where(covered,.2,1.)
        mu,cov = np.zeros(5),np.eye(5)*.6
        prior = None
        for j in range(4):
            z = rng.multivariate_normal(mu,cov,12)
            z[0] = mu if prior is None else prior
            offsets = np.clip(z,-2.,2.)*[.115,.065,.14,.21,.15]
            ok,cost = evaluate(offsets)
            utility = w@ok-.08*(w@np.clip(cost+20.*ok,0.,10.))/w.sum()
            rank = np.argsort(-utility)
            i = rank[0]
            elite = z[rank[:4]]
            mu = elite.mean(0)
            cov = .3*cov+.7*np.cov(elite.T)+.015*np.eye(5)
            prior = z[i].copy()
            history.append(dict(k=k,j=j,earned=int(ok[:,i].sum()),
                extra=int(sum(ok[:,i]&~covered)),merit=float(utility[i])))
        covered |= ok[:,i]
        strokes.append(offsets[i])
        print(k,history[-1],int(covered.sum()),flush=True)
    return np.array(strokes),history


def compare(rows,ids):
    x = np.array([r['early'] for r in rows[:97]])
    y = np.array([r['legal'] for r in rows])[:,[0,*ids]]
    models = [V.Values(x,y[:97].astype(float),mode) for mode in ROLES]
    out = []
    for r,options in zip(rows[97:],y[97:],strict=True):
        q = np.array(r['early'])
        actions = [m.choose(q) for m in models]
        paid = options[actions].tolist()
        for m,a,b in zip(models,actions,paid,strict=True):
            m.feedback(q,a,b)
        out.append(dict(launch=r['launch'],prefix=r['prefix'],picks=actions,paid=paid))
    def coverage(sub):
        available = sub[~sub[:,0],1:]
        return dict(legal=sub.sum(0).tolist(),saves=available.sum(0).tolist(),
                    union=int(available.any(1).sum()))
    return dict(train=coverage(y[:97]),held=coverage(y[97:]),policy=V.stats(out),out=out)


def report(rows):
    assert len(rows)==149
    for k in ('release','launch'):
        assert {r[k] for r in rows[:97]}.isdisjoint(r[k] for r in rows[97:])
    a,b,c = [compare(rows,list(ids)) for ids in ([1],range(2,6),range(6,10))]
    x = c['policy']['legal']
    return dict(plain=a,random=b,learned=c,coverage_pass=c['held']['union']>=max(6,b['held']['union']+2),
        policy_pass=x[1]>=max(x[0]+2,x[2],x[3]+1,x[4]+1) and c['policy']['lost'][1]<=1)


def run(slot):
    p = _read(PLAN)
    for plan in (p,_read(S.PLAN),_read(E.PLAN)):
        assert all(_hash(Path(f))==h for f,h in plan['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    start = process_time()
    center = _read(E.PLAN)['center']
    train = _read(E.ROOT/'summary.json')['rows'][:82]
    rows,cuts = [],[]
    for s,(_,r,pt,w,c,latch) in zip(_read(S.ROOT/'summary.json')['rows'],samples(m),strict=True):
        assert s['prefix']==r['prefix']
        sign = U.A.A.side(w['ticks'][0]['x'])
        goal = E.readout(E.exclude(train,s),s['early'],sign,center)[3]
        rows.append({k:s[k] for k in ('prefix','panel','launch','release','early','fault')})
        cuts.append((w['ticks'][6]['ref'],goal,sign,c,latch,D.tape(pt,w['t']+6)))
    def score(cut,offsets,check=False):
        ref,goal,sign,c,latch,tape = cut
        moves = E.drive(ref,H.options(goal,sign,offsets),m.limits)
        if check:
            moves = np.concatenate([tape[None],moves])
        return D.score(a,sim,c,latch,moves)
    practice = [c for c,r in zip(cuts[:97],rows[:97]) if r['fault']]
    assert len(practice)==46
    def evaluate(offsets):
        results = [score(c,offsets) for c in practice]
        return np.array([z['legal'] for z in results]),np.array([U.T.cost(z) for z in results])
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        strokes,history = optimize(evaluate,np.random.default_rng(p['seed']),len(practice))
        offsets = np.vstack([_read(H.PLAN)['trims'][:5],strokes])
        for r,c in zip(rows,cuts,strict=True):
            z = score(c,offsets,True)
            assert bool(z['legal'][0])!=bool(r['fault'])
            r.update(legal=z['legal'].tolist(),hit=(z['approach'][:,18]>0).tolist())
    results = report(rows)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,cpu=process_time()-start,
                                    offsets=offsets.tolist(),history=history,**results))
    for k in ('plain','random','learned'):
        print(k,{j:t for j,t in results[k].items() if j!='out'})


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
