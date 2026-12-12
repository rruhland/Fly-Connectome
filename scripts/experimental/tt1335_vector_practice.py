"""Teach a shared preparation with paired physical trials on fast left misses."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import tt1284_onset_practice as O, tt1282_fast_consensus as X, tt1303_left_windows as L
from .tt4_transfer_trial import _hash,_read,_write

P,U = X.P,X.U
ROOT = Path('artifacts/tt1335_vector_practice')
PLAN = ROOT/'protocol.json'
BASIS = np.zeros((32,2))
BASIS[:10] = np.c_[np.ones(10),np.linspace(-1.,1.,10)]


def active(x):
    if x is None or x[4]>=-4.25 or x[5]>=0:
        return False
    t = (-1.53-x[1])/x[4]
    return x[0]+x[3]*t<-.20


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (X,O,U,P,P.T,P.V,L,P.E)]
    files += [Path(__file__),P.PLAN,P.ROOT/'summary.json',O.DATA,O.PLAN,O.ROOT/'summary.json',
              L.PLAN,L.ROOT/'summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Practice on TT1284 fast left misses identified at onset by '
        'descending optical vx projection to y -1.53 below x -.20. Add a '
        'shared constant and slope on each drive for the first ten controls. '
        'Estimate changes of three-dimensional departure error from physical '
        'paired perturbations on all eligible launches. Fit one ridge inverse '
        'pooled across shots, repeat three times. TT916 target. Legal awards '
        'anchor the fit at the current action. Teacher sees separation in '
        'practice only. Practice uses historical camera updates and original '
        'finish, refreshed encoder feedback. Recheck with changed finish. '
        'No existing wins in training. TT1301 is selected historical transfer '
        'with known failures only and unseen launch IDs for this fit.',
        gate='For at least two wins after refreshing the finish and more than '
        'sign reversal, try live TT1301 with the best training round. Require '
        'at least three new wins there, then check earlier held successes.'))


def read(rows,m):
    info = _read(O.ROOT/'summary.json')
    assert _hash(O.DATA)==info['fixture']
    with np.load(O.DATA) as f:
        for meta,s,b in zip(info['rows'],f['state'],f['received'],strict=True):
            r = rows[meta['index']]
            if not active(r['onset']):
                continue
            w,tape,mem = X.initial(r)
            assert not r['paid'] and w['ticks'][0]['x']==r['onset']
            args = (m.actor.gain,np.array(w['ticks'][0]['q']),np.array(w['pre'][-1]['q']),
                    np.array(w['ticks'][0]['ref']),m.limits[0])
            d,n = U.raw(m,mem,w,tape)
            yield (r,P.cache._Cut(s,b,args),meta['latch'],d,n,w,tape,mem)


def grade(a,sim,cases,z):
    change = BASIS@z.reshape(-1,2,5)
    records = []
    for r,c,latch,d,n,*_ in cases:
        c.restore(a)
        with P.V.referee(latch):
            t = P.E.measure(sim,c.args,d+change)
        f = t['exit']
        target = (np.array([0.,.685,.779])-f[:,5:8])/.6
        target[:,2] += .5*9.81*.6
        records.append(dict(launch=r['launch'],legal=t['legal'].tolist(),
            hit=(f[:,1]>0).tolist(),error=(f[:,2:5]-target).tolist()))
    return records


def fit(records,step):
    maps,goals = [],[]
    for r in records:
        y = np.array(r['error'])
        ok = np.array(r['hit'])
        if not ok[0]:
            continue
        # A missing departure has no measured direction. Ignore that contrast.
        mask = ok[1:11]&ok[11:]
        slope = ((y[1:11]-y[11:])/(2*step)).T
        slope[:,~mask] = 0.
        maps.append(slope)
        goals.append(np.zeros(3) if r['legal'][0] else -y[0])
    j,g = np.vstack(maps),np.hstack(goals)
    delta = np.linalg.solve(j.T@j+len(maps)*4.*np.eye(10),j.T@g)
    return delta*min(1.,.28/max(1.e-10,np.linalg.norm(delta)))


def refresh(a,sim,m,cases,z):
    out = []
    change = BASIS@z.reshape(-1,2,5)
    for r,c,latch,d,n,w,tape,mem in cases:
        c.restore(a)
        def run(batch):
            return U.trial(sim,c.args,batch,np.full(len(batch),n),np.zeros((len(batch),6,5)),latch)
        y,h = run(d+change)
        assert y[0]==r['paid']
        new = np.array([U.raw(m,mem,w,tape,row)[0] for row in h])
        awards,actual = run(new+change)
        np.testing.assert_allclose(actual[:,:11,6:11],h[:,:11,6:11],rtol=0.,atol=1.e-8)
        assert awards[0]==r['paid']
        out.append(dict(launch=r['launch'],fixed=y.tolist(),refreshed=awards.tolist()))
    return out


def run(slot):
    cfg = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in cfg['pins'].items())
    start = process_time()
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    sim = P.cache._env(a).engine.predict
    m = P.T.motor('prior')
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]),patch.object(U,'Y',P.T):
        cases = list(read(_read(P.ROOT/'summary.json')['rows'],m))
        held = _read(L.ROOT/'summary.json')['rows']
        assert not {r['launch'] for r,*_ in cases}&{r['launch'] for r in held}
        print(len(cases),sum(active(r['onset']) for r in held),flush=True)
        centers,history = [np.zeros(10)],[]
        step = .08
        for i in range(3):
            batch = centers[-1]+np.vstack([np.zeros(10),step*np.eye(10),-step*np.eye(10)])
            records = grade(a,sim,cases,batch)
            history.append(records)
            centers.append(centers[-1]+fit(records,step))
            print(i,centers[-1],sum(v['legal'][0] for v in records),flush=True)
        z = np.array([*centers,*[-u for u in centers[1:]]])
        out = refresh(a,sim,m,cases,z)
        scores = np.array([r['refreshed'] for r in out]).sum(0)
        idx = 1+int(scores[1:4].argmax())
        passed = bool(scores[idx]>=2 and scores[idx]>scores[idx+3])
        _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=out,z=z.tolist(),step=step,
            scores=scores.tolist(),pick=idx,passed=passed,history=history,cpu=process_time()-start))
        print(scores,passed)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
