"""Learn from balanced perturbations around the ordinary elbow release."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from scipy.stats import qmc
from scipy.special import ndtri
from . import tt1702_elbow_timing as T, tt1770_momentum as M
from .tt4_transfer_trial import _hash,_read,_write

P,D = T.P,T.D
ROOT = M.ROOT
PLAN = ROOT/'protocol.json'
DATA = ROOT/'practice.npz'


def design():
    ROOT.mkdir()
    src = _read(T.T.ROOT/'summary.json')['rows']
    for k in ('launch','release'):
        assert set(r[k] for r in src[:122]).isdisjoint(r[k] for r in src[122:])
    files = [Path(__file__),Path(M.__file__),Path(T.__file__),T.T.PLAN,T.PLAN,
             T.T.ROOT/'summary.json',T.ROOT/'summary.json']
    pins = {str(f):_hash(f) for f in files}
    _write(PLAN,dict(pins=pins,seed=17701212,split=122,
        method='Practice on fast wings in the first 122 TT1700 arrivals. Probe six '
        'time-aligned channels in 32 antithetic pairs around TT1702 elbow release. '
        'Estimate a direct linear policy for continuous changes in release, braking, '
        'tuck, shoulder, wrist bend and reflected roll. Reward-weighted paired '
        'differences across common perturbations. Test on the remaining 80 and TT1703 '
        'ordinary replies. Reissue later commands unchanged, no live feedback.'))


def practice():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    src = _read(T.T.ROOT/'summary.json')['rows']
    start = process_time()
    P.S.C.worker([1])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    draws = ndtri(qmc.Sobol(6,seed=p['seed']).random_base2(5)).clip(-2.,2.)
    delta = draws*[.78,.70,.70,.72,.65,.58]
    center = np.eye(6)[0]
    params = np.vstack((np.zeros(6),center,center+delta,center-delta))
    rows = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for i,(r,pt,w,c,latch) in enumerate(T.T.items(m)):
            if i>=p['split']:
                break
            assert r['prefix']==src[i]['prefix']
            tr = M.cue(w['ticks'][:7])
            if tr is None:
                continue
            key,clock,sign = tr
            b = M.basis(clock,sign)
            np.testing.assert_array_equal(b[0],T.pulses(w['ticks'][0]['x'])[4])
            tape = D.tape(pt,w['t']+6)
            u = np.clip(tape+np.einsum('ni,ijk->njk',params,b),-.8,.8)
            z = D.score(a,sim,c,latch,u)
            assert r['paid']==z['legal'][0]
            rows.append((key,z['legal'],r['prefix'],z['exit'][:,2:5]))
    x,legal,prefix,v = map(np.asarray,zip(*rows))
    np.savez_compressed(DATA,x=x,legal=legal,prefix=prefix,v=v,params=params)
    print(len(x),legal.sum(0)[:2],legal.any(1).sum(),process_time()-start,flush=True)


if __name__=='__main__':
    globals()[sys.argv[1]]()
