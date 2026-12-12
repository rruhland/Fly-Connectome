"""Select informative whole-stroke practice attempts from earlier reward patterns."""
from pathlib import Path
from time import process_time
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt1942_impact_replay as C, tt1931_phase_transfer as T
from .tt4_transfer_trial import _hash,_read,_write

P,B = T.P,T.B
ROOT = Path('artifacts/tt1943_active_practice')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'results.npz'
SOURCE = T.ROOT/'results.npz'
ROLES = ['adaptive','frozen','global','shuffled','random']


def design():
    ROOT.mkdir()
    paths = [Path(m.__file__) for m in (C,T,T.D,B,B.A,B.M,B.V)]
    paths += [Path(__file__),C.DATA,C.PLAN,C.ROOT/'summary.json',T.PLAN,SOURCE,
              T.ROOT/'summary.json',T.S.ROOT/'summary.json',B.BANK,B.M.PLAN]
    _write(PLAN,dict(pins=B.A.pins(paths),roles=ROLES,
        method='All TT1940 prior earned approaches at +6. Apply TT1931 phase '
        'motion from TT1930 memory with 129 offsets including zero. Native '
        'teacher only. For each query, weight the 85 earlier TT1931 binary '
        'reward patterns by proximity to public context. Try the highest '
        'weighted success rate among unused movements. After each practice '
        'loss reduce weights of incompatible situations by 90 percent. Stop '
        'at first award or 16 attempts. Compare identical initial frozen ranking, '
        'adaptive with uniform weights, shuffled contexts, and uniform draws '
        'without replacement (exact expected coverage). Evaluate original '
        'faults separately. No deployment or same-shot retries in play.',
        gate='To advance contextual active search require >=2 more original '
        'faults solved at eight trials than frozen and greater than random '
        'expectation and both global and shuffled. If full library fails to '
        'recover at least 7 of 11, replace movement family.'))


def run(slot):
    for k,v in _read(PLAN)['pins'].items():
        assert _hash(Path(k))==v
    with np.load(B.BANK) as f:
        bank = dict(f)
    ref = _read(T.S.ROOT/'summary.json')['rows']
    seen = {k:set(bank[k])|{r[k] for r in ref} for k in ('launch','release')}
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    start = process_time()
    rows,keys,out = [],[],[]
    with np.load(SOURCE) as f:
        z = f['z']
        np.testing.assert_array_equal(z,T.proposals())
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for r,pt,w,c,latch in C.load(m,6):
            release = B.A.finger(pt['shot'])
            assert r['launch'] not in seen['launch'] and release not in seen['release']
            ticks = w['ticks'][:7]
            x,s,eta,paths = T.curves(ticks,bank)
            moves = T.drive(ticks[6],m.limits,s,eta,paths[0],z)
            u = np.concatenate([T.D.tape(pt,w['t']+6)[None],moves])
            result = T.D.score(a,sim,c,latch,u)
            y = result['legal']
            assert y[0]==r['paid'] and bool(result['approach'][0,18])==r['touched']
            if r['touched']:
                v = next(e['velocity'] for e in pt['events'] if e['step']>w['t']
                         and e.get('collider')=='learner_racket')
                np.testing.assert_allclose(result['exit'][0,2:5],v,atol=1.e-7,rtol=0.)
            rows.append(dict(prefix=r['prefix'],launch=r['launch'],leg=r['leg'],release=release))
            keys.append(x)
            out.append({k:result[k] for k in ('legal','approach','exit','landing')})
            print(len(rows),int(y[1:].sum()),round(process_time()-start,2),flush=True)
    np.savez_compressed(DATA,keys=keys,**{k:np.stack([v[k] for v in out]) for k in out[0]})
    _write(ROOT/'index.json',dict(protocol=_hash(PLAN),data=_hash(DATA),rows=rows,cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
