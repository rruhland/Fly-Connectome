"""Does front-loading the final preparation change impact if the later target is fixed?"""
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt1490_recovery_cuts as N
from .tt4_transfer_trial import _hash, _read, _write

L, D, P = N.L, N.D, N.P
ROOT = Path('artifacts/tt1491_recovery_timing')
PLAN = ROOT/'protocol.json'
ROLES = ['prior', 'pan_early','pan_late','bend_early','bend_late','both_early','both_late']


def design():
    paths = [Path(__file__), Path(N.__file__), Path(L.__file__), N.ROOT/'summary.json',
             D.ROOT/'summary.json', L.ROOT/'summary.json', N.DATA, D.DATA]
    return dict(roles=ROLES,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
        method='Historical timing intervention after the previous shot. Shift up to .35 '
        'normalized rate in the net direction of preparation from each of the first six '
        'swing commands to its paired command six controls earlier. Reverse for delay. '
        'Preserve the reference at +6 and leave all subsequent joint commands fixed. '
        'Use every earned reply in TT1430 and TT1451 prior, grade the isolated award '
        'in the TT1432 referee. Timing and commands include hindsight. No player change, '
        'new camera, or online test. Pan gap of .10 radians at onset identified after '
        'looking at both sets. Check all unedited impacts and awards. Count wins lost '
        'as well as faults saved. Evaluate pan first and bend and combined as controls.')


def tapes(u):
    out = np.tile(u[None], (len(ROLES),1,1))
    for i,j in enumerate([0,3]):
        a,b = u[:6,j],u[6:12,j]
        for k,sign in enumerate([1,-1]):
            direction = sign*np.sign(a.sum())
            delta = direction*np.minimum(.35,np.minimum(.8-direction*a,.8+direction*b))
            for role in (1+2*i+k,5+k):
                out[role,:6,j] += delta
                out[role,6:12,j] -= delta
    assert np.max(abs(out))<=.8000000001
    np.testing.assert_allclose(out[:,:12].sum(1),np.tile(u[:12].sum(0),(len(out),1)),atol=1.e-12)
    return out


def run_one(a,sim,r,pt,w,c,latch):
    t,k = w['t'],r['leg']
    u = np.array(pt['actions'][t-6:t-6+L.LENGTH])[:,:5]
    d = tapes(np.pad(u,((0,L.LENGTH-len(u)),(0,0))))
    trace = np.full((len(d),120,17),np.nan)
    call = sim.trajectories
    with patch.object(sim,'trajectories',lambda *args,**kw:call(*args,traces=trace,**kw)):
        z = L.measure(a,sim,c,latch,d)
    hit = z['approach'][:,18]>0
    assert z['legal'][0]==r['paid'] and hit[0]==r['touched']
    if hit[0]:
        expected = next(e['velocity'] for e in pt['events'] if e['step']>t
                        and e.get('collider')=='learner_racket')
        np.testing.assert_allclose(z['exit'][0,2:5],expected,atol=1.e-7,rtol=0.)
    np.testing.assert_allclose(trace[0,6,6:11],w['ticks'][0]['q'][:5],atol=1.e-8)
    np.testing.assert_allclose(trace[:,11,11:16],np.tile(w['ticks'][6]['ref'][:5],(len(d),1)),atol=1.e-8)
    old,now = pt['placements']['delivered'][k-1:k+1]
    lag = np.subtract(w['ticks'][0]['ref'],w['ticks'][0]['q'])[:5]
    delta = trace[:,6,6:11]-trace[0,6,6:11]
    return dict(prefix=r['prefix'],launch=r['launch'],leg=k,family=r['family'],slot=r['slot'],
        previous=t-old['near_contact']['step'],rival=t-now['far_contact']['step'],
        lag=lag.tolist(),pan_shift=delta[:,0].tolist(),bend_shift=delta[:,3].tolist(),
        legal=z['legal'].tolist(),touch=hit.tolist(),forward=z['exit'][:,3].tolist())


def stats(rows):
    y = np.array([r['legal'] for r in rows])
    gap = np.array([r['lag'][0] for r in rows])
    delta = np.array([r['pan_shift'] for r in rows])
    return dict(n=len(rows),legal=y.sum(0).tolist(),saved=(y&~y[:,:1]).sum(0).tolist(),
        lost=(~y&y[:,:1]).sum(0).tolist(),possible=int(y.any(1).sum()),
        pan_error=np.median(abs(gap[:,None]-delta),0).tolist(),
        elapsed=np.median([[r['previous'],r['rival']] for r in rows],0).tolist())


def summarize(rows):
    return dict(all=stats(rows),large=stats([r for r in rows if abs(r['lag'][0])>=.1]),
        small=stats([r for r in rows if abs(r['lag'][0])<.1]),
        fast_wing=stats([r for r in rows if r['family']!='other']))


def run():
    ROOT.mkdir(exist_ok=True)
    if not PLAN.exists():
        _write(PLAN,design())
    assert _read(PLAN)==design()
    assert all(_hash(Path(f))==h for f,h in _read(D.PLAN)['pins'].items())
    start = process_time()
    P.S.C.worker([3])
    a = P.S.M.WORLD[0][0]
    m = P.T.motor('prior')
    sim = P.cache._env(a).engine.predict
    groups = {}
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for name,loader in [('tt1451',N.load),('tt1430',L.load)]:
            rows = [run_one(a,sim,*case) for case in loader(m)]
            groups[name] = dict(rows=rows,stats=summarize(rows))
            print(name,groups[name]['stats'],process_time()-start,flush=True)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),groups=groups,cpu=process_time()-start))


if __name__=='__main__':
    run()
