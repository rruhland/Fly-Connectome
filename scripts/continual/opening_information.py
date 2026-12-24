"""CL783. Diagnostic ablation of CL781. All optimizations are evaluator only."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import cross_blade as source, free_motion_fit as shared

ROOT=Path("artifacts/cl783_opening_information")
ROLES=("time","aim","speed","response","public")
teacher,sim=source.teacher,source.sim
room=teacher.room


def visible(issued,read):
    old,latest=np.asarray(issued[-2:],dtype=float)
    return dict(start=len(issued),previous=latest,delta=latest-old,
                time=read['h'],aim=read['aim']-latest.sum(),speed=read['demand'])


def hidden(ref,plan):
    """The original CL778 desired increments, using hindsight from the flex run."""
    w=teacher.diag.Capture(sim.motor.prior.rig_for(ref['mode'],True)[0],ref['seed'],'drop')
    if ref['swap']:
        w.flex.omega*=1.27
    start=plan['start']
    end=start+len(plan['targets'])
    h=ref['contacts'][1]['time']*30+15
    u=np.asarray([x['issued'][1:4] for x in ref['trace']])
    du=np.diff(u,axis=0,prepend=0.)[start:end]
    def response(age):
        return room.kernels(age,w,ref['swap'])
    a,v=response(h-np.arange(start,end))
    aim,speed=np.stack([a.ravel(),v.ravel()])@du.ravel()+[0.,plan['extra']]
    return dict(time=h-start,aim=aim,speed=speed,response=response)


def common(age):
    return shared.position(age),shared.velocity(age)


def solve(start,previous,delta,time,aim,speed,response=common):
    n=int(np.ceil(time-1.e-8))
    assert n>0
    a,b=response(time-np.arange(n))
    effect=np.stack([a.ravel(),b.ravel()])
    weights=np.array([1/.8,1/.04])
    eye=np.eye(3*n)
    cumulative=np.kron(np.tril(np.ones((n,n))),np.eye(3))
    change=eye-np.eye(3*n,k=-3)
    matrix=np.vstack([weights[:,None]*effect,.36*change,.15*eye,.25*cumulative[-3:]])
    target=np.r_[weights*[aim,speed],.36*delta,np.zeros(6*n-3),-.25*previous]
    prev=np.tile(previous,n)
    limits=room.LinearConstraint(cumulative,-room.LIMIT-prev,room.LIMIT-prev)
    def loss(x):
        residual=matrix@x-target
        return .5*residual@residual,matrix.T@residual
    fit=room.minimize(loss,np.zeros(3*n),jac=True,method='SLSQP',
                      bounds=[(-8*room.TICK,8*room.TICK)]*(3*n),constraints=limits,
                      options=dict(maxiter=120,ftol=1.e-6))
    if not fit.success:
        raise ValueError(fit.message)
    return dict(start=start,targets=(prev+cumulative@fit.x).reshape(n,3).tolist(),
                h=float(time),aim=float(aim),speed=float(speed),expected=(effect@fit.x).tolist())


def opening(r):
    j=next(i for i,t in enumerate(r['trace']) if t['opening'])
    return visible([t['issued'][1:4] for t in r['trace'][:j]],r['trace'][j]['readout'])


def cases(i):
    path=source.ROOT/f'part-{i}.json.gz'
    assert sha256(path.read_bytes()).hexdigest()==json.loads((source.ROOT/'results.json').read_text())['hashes'][str(path)]
    crossed={r['seed']:r for r in sim.play.read(path) if r['source_flex'] and r['role']=='extra_speed'}
    cases=[(key,r,o) for key,r,o,_ in source.cases(i) if o['role']=='extra_speed']
    hidden_by_seed={key['seed']:hidden(r,o['plan']) for key,r,o in cases if key['flex']}
    for key,ref,own in cases:
        donor=own if key['flex'] else crossed[key['seed']]
        obs=opening(ref)
        priv=hidden_by_seed[key['seed']]
        original=solve(**dict(obs,**priv))
        assert original['start']==donor['plan']['start']
        np.testing.assert_allclose(original['targets'],donor['plan']['targets'],rtol=0,atol=1.e-10)
        for role in ROLES:
            args=obs if role=='public' else dict(obs,**{k:v for k,v in priv.items() if k!=role})
            yield key,ref,donor,role,solve(**args)


def run(i):
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    model=sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    rows=[]
    with patch.object(sim.motor.long_offer,'LAST',59),patch.object(sim.play.desk,'World',sim.law('low')), \
            sim.play.engine(teacher.SCRIPT) as engine:
        for key,_,_,role,plan in cases(i):
            r=sim.motor.offer(key,role,model,teacher.exchange(engine,plan))
            rows.append(dict(r,plan=plan))
            print(r['seed'],r['flex'],role,len(r['contacts']),flush=True)
    sim.play.save(ROOT/f'part-{i}.json.gz',rows)
    print('Python CPU',process_time()-start)


if __name__=='__main__':
    run(int(sys.argv[1]))
