"""CL1596. Diagnostic reachable heights at fixed later velocity."""
from functools import lru_cache
import json
from pathlib import Path
from statistics import median

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from . import matched_opening as src, paired_lift_prefix as log

ROOT = Path('artifacts/cl1596_early_reserve')
STEP = src.STEP
T = 10


def vectors(response):
    # Positive decision variables decrease the pitch target.
    taps = np.asarray(response).reshape(3, 8)
    def height(t):
        j = np.arange(1, T+1)
        sums = np.column_stack([np.r_[0, a.cumsum()][np.clip(t-j+1, 0, 8)] for a in taps])
        return (-STEP*src.LEV*sums).ravel()
    return height(6), 15*(height(10)-height(8))


def forward(v, response):
    commands = -STEP*np.asarray(v).cumsum(axis=0)
    enc = np.stack([np.convolve(q, a)[:T] for q,a in
                    zip(commands.T, np.asarray(response).reshape(3, 8))],axis=1)
    y = enc@src.LEV
    np.testing.assert_allclose(y[5], src.project(commands[:6], response), atol=1.e-8)
    return float(y[5]), float(15*(y[9]-y[7]))


def validate(v, origin):
    assert v.shape==(T,3) and np.all(v==np.rint(v)) and v.min()>=0 and v.max()<=8
    assert not v[-1].any()
    change = np.diff(v, axis=0, prepend=np.zeros((1,3)))
    assert abs(change[:6]).max()<=7 and abs(change[6:]).max()<=4
    u = np.zeros(3)
    for inc in v:
        assert np.array_equal(-inc,src.bounded(-inc,u,np.asarray(origin)))
        u -= inc
    return float(np.abs(change).sum()+.02*v.sum())


def solve(origin, models, target=None, speed=0):
    """Integer feasibility for monotone increments with linear auxiliary variables."""
    N = T*3
    mat = np.eye(2*N+1)
    v,w,y = mat[:N],mat[N:2*N],mat[-1]
    rate = v.reshape(T,3,-1)
    diff = np.diff(rate, axis=0, prepend=np.zeros((1,3,len(y)))).reshape(N,-1)
    acc = np.repeat([7]*6+[4]*4,3)
    # Each row is a linear upper bound. Reserve max(0, v - 4) more counts.
    q = rate.cumsum(axis=0).reshape(N,-1)
    travel = np.tile(34+np.minimum(origin,0), T)
    constraints = [LinearConstraint(diff,-acc,acc),LinearConstraint(diff-w,-np.inf,0),
                   LinearConstraint(-diff-w,-np.inf,0),LinearConstraint(q,-np.inf,travel),
                   LinearConstraint(q+v,-np.inf,travel+4)]
    for response in models.values():
        a,b = vectors(response)
        if target is None:
            constraints.append(LinearConstraint(y-a@v,-np.inf,0.))
        else:
            constraints.extend([LinearConstraint(a@v,target-5,target+5),
                                LinearConstraint(b@v,speed+.001,np.inf)])
    objective = -y if target is None else .02*v.sum(axis=0)+w.sum(axis=0)
    sol = milp(objective,integrality=np.r_[np.ones(N),np.zeros(N+1)],
               bounds=Bounds(0,np.r_[np.full(N-3,8),np.zeros(3),acc,100]),
               constraints=constraints,options=dict(time_limit=10.,mip_rel_gap=1.e-7))
    if sol.status!=0:
        return dict(status=int(sol.status))
    x = np.rint(sol.x[:N]).astype(int).reshape(T,3)
    cost = validate(x,origin)
    effects = {k:forward(x,a) for k,a in models.items()}
    height = min(h for h,s in effects.values())
    if target is None:
        assert abs(height+sol.fun)<1.e-5
    else:
        assert abs(cost-sol.fun)<1.e-5
        assert all(abs(h-target)<=5.00001 and s>speed for h,s in effects.values())
    return dict(status=0,increments=(-x).tolist(),minimum=height,cost=cost,effects=effects)


def report():
    files = [ROOT/'PROTOCOL.md',Path(__file__),src.ROOT/'results.json.gz',
             *[Path(m.__file__) for m in (src,src.prior,src.arm,src.arm.logs,src.desk_energy,log)]]
    previous = src.prior.read(files[2])
    desk = {r['key']:r['enc200'] for r in previous['rows']['desk']}
    common = median(desk.values())
    pins = {}
    _,models = src.recording(pins)
    cases = {}
    @lru_cache(None)
    def request(o, both, target=None, speed=0):
        subset = models if both else dict(earlier=models['earlier'])
        cases[str(len(cases))] = dict(origin=o,both=both,target=target,speed=speed,
                                      **solve(o,subset,target,speed))
        return str(len(cases)-1)
    def tasks(origin,goal):
        return {k:request(origin,both,goal,v) for k,both,v in
                [('joint',True,50),('high',True,150),('earlier',False,50)]}
    offers,links = [],[]
    for n in ('even','locked','mixed'):
        for g in range(4):
            path = src.ROOT.parent/f'{src.size.STREAMS[n]}{g}.json.gz'
            files.append(path)
            assert previous['pins'][str(path)]==src.size.view.cpu.digest(path)
            for r in src.prior.read(path):
                active = [t for t in r['trace'] if t['choice']]
                if not active:
                    continue
                assert len(active)>=10 and all(t['choice']['period'] is None for t in active[:6])
                origin = np.array(r['prefix']['origin'][1:4])/STEP
                assert np.all(origin==np.rint(origin))
                o = tuple(origin.astype(int).tolist())
                tag = dict(panel=n,key=r['seed'],origin=o)
                offers.append(dict(**tag,peak=request(o,True),prior=request(o,False),**tasks(o,common)))
                for a,b in previous['stats'][n]['overlap']['links']:
                    if b==r['seed']:
                        links.append(dict(**tag,attempt=a,**tasks(o,desk[a])))
    assert len(offers)==53
    return dict(offers=offers,links=links,cases=cases,desk=desk,common=common,
                pins={**log.pins(files),**pins},cpu=src.size.view.cpu.cpu())


if __name__=='__main__':
    data = report()
    with (ROOT/'results.json').open('x') as f:
        json.dump(data,f,allow_nan=False)
        f.write('\n')
    print(len(data['cases']),data['cpu'])
