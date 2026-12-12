"""Apply identical rate deviations to earlier wins and newly found practice strokes."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt1476_rehearsal as R
from .tt4_transfer_trial import _hash,_read,_write
A,C,P,D = R.A,R.C,R.P,R.D
ROOT = Path('artifacts/tt1478_motion_stability')
PLAN = ROOT/'protocol.json'
N = 12


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (R,A,C,D,P.E)]
    files.extend([Path(__file__),C.PLAN,C.DATA,R.PLAN,R.ROOT/'summary.json'])
    files.extend(R.ROOT.glob('case-*.json.gz'))
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Independent perturbation sample for all TT1476 accepted examples, '
        'including every control solution. Same six positive and six negative '
        'smooth changes per case across arms. Compare stability of the original '
        '24 wins separately. No adaptation to these checks. Report score by '
        'attempt budget for >=10 of 12 retained. A different population of '
        'shots won originally. The teacher uses historical cut physics only.',
        roles=['prior',*R.ROLES],n=N))


def checks(i,tapes):
    rng = np.random.default_rng([14781212,i])
    u,v = rng.normal(size=(2,N//2,1,5))
    z = .012*(u+np.linspace(-1.,1.,20)[:,None]*v)
    test = np.repeat(np.array(tapes)[:,None],N+1,axis=1)
    test[:,1:,:20] = np.clip(test[:,1:,:20]+np.concatenate([z,-z]),-.8,.8)
    return test.reshape(-1,32,5)


def stats(rows):
    n = np.array([r['rounds'] for r in rows])
    v = np.array([r['retained'] for r in rows])
    return dict(accepted=(n<=4).sum(0).tolist(),kept=np.maximum(v,0).sum(0).tolist(),
          reliable=[((v>=10)&(n<=i)).sum(0).tolist() for i in range(1,5)],
          unique=int((v[:,1:]>=10).any(1).sum()))


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    rows = []
    start = process_time()
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for i,(r,pt,w,c,latch) in enumerate(C.load(m)):
            rounds,kept = [5]*5,[-1]*5
            tapes = []
            if r['paid']:
                tapes.append(D.tape(pt,w['t']))
                rounds[0] = 0
            else:
                v = _read(R.ROOT/f'case-{i:02}.json.gz')
                assert v['prefix']==r['prefix']
                for j,z in enumerate(v['roles'],1):
                    if z['round']:
                        rounds[j] = z['round']
                        tapes.append(A.drive(w['ticks'][0],np.array(z['path'])[None],m.limits)[0])
            if tapes:
                y = D.score(a,sim,c,latch,checks(i,tapes))['legal'].reshape(-1,N+1)
                assert y[:,0].all()
                for j,b in zip(np.flatnonzero(np.array(rounds)<=4),y[:,1:].sum(1),strict=True):
                    kept[j] = int(b)
            rows.append(dict(prefix=r['prefix'],launch=r['launch'],rounds=rounds,retained=kept))
    out = stats(rows)
    _write(ROOT/'summary.json',dict(rows=rows,stats=out,protocol=_hash(PLAN),cpu=process_time()-start))
    print(out)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
