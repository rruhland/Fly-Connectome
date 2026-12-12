"""Test whether more accurate command response changes fast legal returns."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys

import numpy as np
from . import tt1380_motor_history as B, tt697_anticipated_contact as C
from . import tt1282_fast_consensus as X, tt1303_left_windows as L
from .tt4_transfer_trial import _hash, _read, _write

P,U = X.P,X.U
ROOT = Path('artifacts/tt1381_motor_readout')
PLAN = ROOT/'protocol.json'


def compressed():
    with np.load(B.MODEL) as f:
        a,b,w = [f['larger_'+k] for k in 'abw']
    assert not a[15:25].any() and not w[16:26].any()
    return np.vstack([a[:15],a[25:]]),b,np.vstack([w[:16],w[26:]])


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists() and _read(B.ROOT/'summary.json')['stats']['passed'][1]
    files = [Path(m.__file__) for m in (B,C,X,L,P,U,P.T)]
    files += [Path(__file__),B.PLAN,B.MODEL,B.ROOT/'summary.json',P.DATA,L.DATA]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Keep TT994 all motion and outcome rules. Replace only the '
        'estimate of movement response used in the existing readout with '
        'the larger TT1380 motor fit. Compare matched isolated legal awards '
        'on TT1280 and TT1303. Check predicted pre-impact body under the '
        'original fixed feedback drive from +10, with no future commands '
        'or simulator input to the readout. Measure contact time and '
        'departure with TT697 and TT1065. Native events only for grading.',
        gate='Seek lower velocity prediction RMS on original feedback movement '
        'and at least two more legal awards with at most one loss and '
        'preserved TT1255 before advancing this drop-in substitution.'))


def prediction(r,w,m,drive,arm,models):
    pt = _read(Path(r['f']))['points'][r['j']]
    h = pt['placements']['delivered'][r['k']]['near_contact']
    obs = w['ticks'][10]
    if h is None or obs['x'] is None or obs['x'][4]>=-.85:
        return None
    j = h['step']-w['t']-1
    if j<=10 or j>20 or j>=len(w['ticks']):
        return None
    v = next(e for e in pt['events'] if e['step']>=h['step'] and e['kind']=='separation'
             and e.get('collider')=='learner_racket')['velocity']
    state = B.state(w)
    errors = []
    for model in models:
        q = C.anticipate(state[8:9,:15],drive[None],m.limits,m.actor.gain,model)[0]
        pred = np.c_[q[j-10],q[j-10]-q[j-11]].T.ravel()[None]
        pos,vel,angle = B.errors(arm,state[j-2:j-1],pred)[0]
        z = C.strike(np.array([obs['x']]),arm.pose(q)[None])[0]
        when = 60*h['time']-w['t']-10
        errors.append([float(pos),float(vel),float(angle),float(60*z[0]-when),
                       float(np.linalg.norm(z[18:21]-v))])
    return errors


def compare(sim,c,r,m,arm,models):
    w,tape,mem = X.initial(r)
    d,n = X.raw(m,mem,w,tape,'prior')
    pred = prediction(r,w,m,d[4:14],arm,models)
    def trial(ds):
        return U.trial(sim,c.args,np.array(ds),np.full(len(ds),n),np.zeros((len(ds),6,5)),r['latch'])
    base,h = trial([d])
    with patch.object(m,'motor',models[1]):
        revised,n2 = X.raw(m,mem,w,tape,'prior',h[0])
    assert n==n2
    np.testing.assert_allclose(d[:4],revised[:4],rtol=0,atol=1.e-9)
    y,trace = trial([d,revised])
    assert y[0]==base[0]==r['paid']
    return dict(panel=r['panel'],launch=r['launch'],leg=r['k'],source=r['source'],legal=y.tolist(),
        changed=bool(np.nanmax(abs(trace[0,:10,11:16]-trace[1,:10,11:16]))>1.e-8),errors=pred)


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    start = process_time()
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    sim = P.cache._env(a).engine.predict
    m = P.T.motor('prior')
    models = [m.motor,compressed()]
    arm,rows = B.R.Arm(),[]
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for src in (P,L):
            for r,c in src.load(m):
                c.restore(a)
                rows.append(compare(sim,c,r,m,arm,models))
    y = np.array([r['legal'] for r in rows])
    e = {r['source']:r['errors'] for r in rows if r['errors']}
    errors = np.sqrt(np.mean(np.array(list(e.values()))**2,axis=0)).tolist()
    saved = int(sum(y[:,1]&~y[:,0]))
    lost = int(sum(y[:,0]&~y[:,1]))
    safe = all(r['legal'][1]>=r['legal'][0] for r in rows if r['panel']==1255)
    stats = dict(errors=errors,n=len(e),legal=y.sum(0).tolist(),saved=saved,lost=lost,
        changed=sum(r['changed'] for r in rows),safe=safe,
        passed=saved-lost>=2 and lost<=1 and safe and errors[1][1]<errors[0][1])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=stats,rows=rows,cpu=process_time()-start))
    print(stats)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
