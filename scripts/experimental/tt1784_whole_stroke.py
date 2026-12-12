"""Can prior full strokes accelerate native practice on deep deliveries?"""
from pathlib import Path
import sys
from time import process_time
if __name__=='__main__':
    sys.setrecursionlimit(4000)
import numpy as np
from . import tt1780_depth_cuts as C, tt1781_depth_cue as Q, tt1551_transfer as A
from .tt4_transfer_trial import _hash, _read, _write

B,P,D = A.B,C.Z.P,C.D
ROOT = Path('artifacts/tt1784_whole_stroke')
PLAN = ROOT/'protocol.json'
N = 24
ROUNDS = 5


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(A.__file__),Path(B.__file__),B.ROOT/'summary.json',
             B.DATA,Path(C.__file__),C.PLAN,C.DATA,C.ROOT/'summary.json',Path(Q.__file__),
             B.H.C.S.R.MODEL, Q.PLAN, Q.ROOT/'summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='On all four TT1745 ordinary follow-ups flagged by the onset TT1781 '
        'cue, compare TT1550 complete strokes in five native practice batches of '
        '24 per arm. Cold starts at neutral with unit variance. Warm replaces '
        'half of batch one by ranked previous legal TT1550 programs, with '
        'perturbations after the first copy. Include the old deep example. '
        'From batch two, refit each distribution on its best five outcomes '
        'and keep those five. Compare first legal budget, and reliability of '
        'the best program at the end on 16 shared fresh perturbations. No '
        'privileged input at deployment. Teacher only, historical on four '
        'previously inspected misses. No claim about first-attempt use.',
        gate='Keep the warm-start strategy for a larger comparison if it solves '
        'at least two more within 48 attempts or saves a full batch in median '
        'with no lower final coverage. Seek three of four solvable overall.'))


def bank(m):
    lessons = _read(B.ROOT/'summary.json')['rows']
    releases = {r['prefix']:A.A.finger(pt['shot']) for r,pt,w,c,latch in B.cases(m)}
    with np.load(B.DATA) as d:
        return [dict(launch=r['launch'],release=releases[r['prefix']],
                **{k:d[k][i] for k in ('x','q','chosen')})
                for i,r in enumerate(lessons) if r['legal'] and not r['offset']]


def update(params,cost,cov):
    best = params[np.argsort(cost)[:5]]
    return best,best.mean(0),.22*cov+.78*np.cov(best.T)+.0004*np.eye(10)


def practice(score,prior,noise,probe):
    mu,cov = np.zeros(10),np.eye(10)
    trials = []
    for i,n in enumerate(noise):
        samples = mu+n@np.linalg.cholesky(cov).T
        if i==0:
            samples[0] = 0
            if prior is not None:
                samples[:N//2] = prior[:N//2]
        else:
            samples[:5] = elite
        z = score(samples)
        elite,mu,cov = update(samples,B.cost(z),cov)
        trials.append(z['legal'].tolist())
    test = score(elite[0]+probe)
    assert bool(test['legal'][0])==bool(np.any(trials))
    first = np.flatnonzero(trials)
    return dict(legal=trials,first=int(first[0])+1 if len(first) else None,
                chosen=elite[0].tolist(),paid=bool(test['legal'][0]),
                stable=int(sum(test['legal'][1:])),exit=test['exit'][0,2:5].tolist())


def run(slot):
    i = int(slot)
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    start = process_time()
    P.S.C.worker([i])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    coef = B.H.C.S.R.Arm().coef
    train = bank(m)
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        selected = [v for v in C.load(m,0) if (Q.cue(v[2]['ticks'][0]['x']) or (0,))[0]>=Q.DEEP]
        assert len(selected)==4
        r,pt,w,c,latch = selected[i]
        assert all(v['launch']!=r['launch'] and v['release']!=A.A.finger(pt['shot']) for v in train)
        t = w['ticks'][0]
        rng = np.random.default_rng(17841212+i)
        p,ids = A.proposals(t,train,coef,rng)
        noise = rng.normal(size=(ROUNDS,N,10))
        probe = np.vstack([np.zeros(10),rng.normal(0,.04,(16,10))])
        def score(z):
            u = B.motion(t['x'],t['ref'],m.limits,coef,z)
            return D.score(a,sim,c,latch,u)
        out = {name:practice(score,prior,noise,probe) for name,prior in
               [('cold',None),('warm',p[A.N:])]}
        _write(ROOT/f'run-{i}.json',dict(protocol=_hash(PLAN),launch=r['launch'],leg=r['leg'],
            prefix=r['prefix'],sources=ids,cpu=process_time()-start,**out))
        print(r['launch'],[(k,v['first'],v['stable']) for k,v in out.items()])


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
