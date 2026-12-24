"""CL778. One hindsight correction. The original actor receives the real receipts."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np
from . import launch_energy as sim, strike_margin as diag

ROOT=Path('artifacts/cl778_assisted_opening')
ROLES=('hold_speed','extra_speed')
room=diag.room
SCRIPT='assisted_opening'


def original(part):
    path=sim.ROOT/f'part-{part}.json.gz'
    hashes=json.loads((sim.ROOT/'results.json').read_text())['hashes']
    assert hashes[str(path)]==sha256(path.read_bytes()).hexdigest()
    records=sim.play.read(path)
    for j in range(0,len(records),4):
        a,b=records[j:j+2]
        assert a['arm']=='low' and b['arm']=='second'
        yield a,b


def teacher(a,b,role):
    assert role in ROLES
    w=diag.Capture(sim.motor.prior.rig_for(a['mode'],a['flex'])[0],a['seed'],'drop')
    if a['swap']:
        w.flex.omega*=1.27
    hit=a['contacts'][1]
    start=next(j for j,r in enumerate(a['trace']) if r['opening'])
    t=hit['time']*30+15
    end=int(np.ceil(t-1.e-8))
    u=np.array([r['issued'][1:4] for r in a['trace']])
    changes=np.diff(u,axis=0,prepend=0.)
    du=changes[start:end].ravel()
    n=end-start
    assert n>0
    tilt,lift=room.kernels(t-np.arange(start,end),w,a['swap'])
    matched=json.loads((diag.ROOT/'results.json').read_text())['records']
    margin,=[r for r in matched if r['seed']==a['seed'] and r['flex']==a['flex']]
    assert margin['actual']==hit['speed']*1000 and b['contacts'][1]['time']==hit['time']
    dv=margin['extra']/1000
    if role=='hold_speed':
        dv=0.
    effect=np.stack([tilt.ravel(),lift.ravel()])
    desired=effect@du+[0.,dv]
    weights=np.array([1/.8,1/.04])
    eye=np.eye(3*n)
    cumulative=np.kron(np.tril(np.ones((n,n))),np.eye(3))
    change=eye-np.eye(3*n,k=-3)
    matrix=np.vstack([weights[:,None]*effect,.36*change,.15*eye,.25*cumulative[-3:]])
    target=np.r_[weights*desired,.36*changes[start-1],np.zeros(6*n-3),-.25*u[start-1]]
    prev=np.tile(u[start-1],n)
    limits=room.LinearConstraint(cumulative,-room.LIMIT-prev,room.LIMIT-prev)
    def loss(x):
        residual=matrix@x-target
        return .5*residual@residual,matrix.T@residual
    fit=room.minimize(loss,np.zeros(3*n),jac=True,method='SLSQP',
              bounds=[(-8*room.TICK,8*room.TICK)]*(3*n),constraints=limits,
              options=dict(maxiter=120,ftol=1.e-6))
    if not fit.success:
        raise ValueError(fit.message)
    targets=(prev+cumulative@fit.x).reshape(n,3)
    return dict(start=start,targets=targets.tolist(),extra=float(dv),
                expected=(effect@(fit.x-du)).tolist())


def exchange(engine,plan):
    def step(header,sample):
        return engine(dict(header,plan=plan) if header else None,sample)
    return step


def run(part):
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    model=sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    rows=[]
    with patch.object(sim.motor.long_offer,'LAST',59),patch.object(sim.play.desk,'World',sim.law('low')), \
            sim.play.engine(SCRIPT) as engine:
        for a,b in original(part):
            key=sim.conditions(a['seed']-77501,a['flex'])
            for role in ROLES:
                plan=teacher(a,b,role)
                r=sim.motor.offer(key,role,model,exchange(engine,plan))
                rows.append(dict(r,plan=plan))
                print(role,r['seed'],r['flex'],len(r['contacts']),flush=True)
    sim.play.save(ROOT/f'part-{part}.json.gz',rows)
    print('CPU',process_time()-start)


if __name__=='__main__':
    run(int(sys.argv[1]))
