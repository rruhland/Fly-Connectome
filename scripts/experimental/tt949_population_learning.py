"""Shared population learning under binary practice awards only."""
from copy import copy
from pathlib import Path
from time import process_time
from types import SimpleNamespace
import sys
import numpy as np
from . import tt948_practice_award as B
from .tt4_transfer_trial import _read,_write,_hash

A,Q,S = B.Q,B.Q.Q,B.Q.S
ROOT = Path('artifacts/tt949_population_learning')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(B.PLAN)
    s = _read(B.ROOT/'summary.json')
    assert s['advance'] and (s['original'],s['tapes'])==(29,39)
    files = [Path(__file__),B.PLAN,B.ROOT/'summary.json',Q.PLAN,Q.ROOT/'summary.json']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    test = {}
    for r in _read(Q.W.ROOT/'summary.json')['rows']:
        j = r['job']
        if j['tag'] in ('old','expanded'):
            b = test.setdefault(j['f'],dict(job=j,cases=[]))
            b['cases'].append(dict(k=r['k'],paid=r['paid']))
    assert sum(len(j['cases']) for j in test.values())==60
    p.update(seed=Q.SEED,test=list(test.values()),
        method='After TT948 exact label validation use TT946 shared '
        'two-component drive basis and three populations with 12 paired '
        'perturbations per round. Use one policy across all 29 right '
        'approaches. Rewards are binary practice outcomes only. '
        'Each spoiled prior win costs an additional point, ties prefer '
        'smaller coefficients. Reuse the isolated arena copies only in '
        'the simulator, never supply hidden data to the policy. Anchors '
        'reconstructed from recorded commands and encoders are training '
        'only. Freeze before any evaluation on TT874 and TT908.',
        gate='Stop below three net gains on training. For live tests '
        'require >=4 net on the 60 other shots with both groups '
        'nonnegative, <=2 losses, better than reversal and >=95% '
        'baseline label agreement. No additional tuning.')
    _write(PLAN,p)


def frozen_episode(a,env,m,pt,c):
    # Keep simulator snapshots opaque to training. Access to a stored
    # rollout is via its binary-grading closure, one per recorded example.
    d,args = A.inputs(m,pt,c['k'])
    np.testing.assert_array_equal(a.joints,args[1])
    sim = copy(env.engine.predict)
    names = ['_joint_increments','_joint_low','_joint_high','_received_bounce',
             'rate_scale','velocity_guard','robust_contact','clearance_margin','motor_envelope']
    sim.arena = SimpleNamespace(data=copy(a.data),**{name:getattr(a,name) for name in names})
    fork = SimpleNamespace(engine=SimpleNamespace(predict=sim))
    def award(delta):
        return A.rewards(fork,d+delta,args)
    return award


def batch(grades,z):
    basis = np.zeros((20,2))
    basis[:8] = np.cos(np.outer((np.arange(8)+.5)*np.pi/8,np.arange(2)))
    delta = basis@z
    return np.stack([grade(delta) for grade in grades])


def learn(grades,labels,seed):
    rng = np.random.default_rng(seed)
    zero = np.zeros((1,2,5))
    center = zero.copy()
    spread = np.full_like(center,.14)
    history = []
    for _ in range(3):
        noise = rng.normal(size=(12,2,5))*spread
        params = np.concatenate([zero,center+noise,center-noise])
        y = batch(grades,params)
        assert np.array_equal(y[:,0],labels)
        lost = (y[:,0,None]-y).clip(min=0).sum(0)
        cost = -y.sum(0)+lost+.05*(params**2).sum((1,2))
        idx = np.argsort(cost)
        elite = params[idx[:6]]
        center = elite.mean(0)[None]
        spread = np.maximum(.025,elite.std(0)[None])
        history.append(dict(params=params.tolist(),paid=y.tolist(),cost=cost.tolist()))
        print('population',int(y[:,idx[0]].sum()),int(lost[idx[0]]),flush=True)
    _,i,j = min((v,i,j) for i,r in enumerate(history) for j,v in enumerate(r['cost']))
    return np.array(history[i]['params'][j]),history


def score(rows):
    a = np.array(rows)
    old,new,rev = a.sum(0).tolist()
    return dict(n=len(rows),old=old,new=new,rev=rev,lost=int(sum(a[:,0]>a[:,1])),net=new-old)


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    with B.context():
        A.L.compiled()
        S.C.worker([0])
        a = S.M.WORLD[0][0]
        a.max_steps = 1000000
        m = A.G.motor('combined')
        grades,labels = [],[]
        t = process_time()
        for i,b in enumerate(p['jobs']):
            grades.extend(A.replay(a,b,m,frozen_episode))
            labels.extend(int(c['paid']) for c in b['cases'])
            print(i,len(grades),round(process_time()-t,1),flush=True)
        assert len(grades)==29 and sum(labels)==16
        before = process_time()
        w,h = learn(grades,labels,p['seed'])
        z = np.stack([np.zeros_like(w),w,-w])
        rows = batch(grades,z).tolist()
        stats = score(rows)
        print(stats,flush=True)
        _write(ROOT/'fit.json.gz',dict(protocol=_hash(PLAN),history=h,weights=w.tolist(),rows=rows,
            stats=stats,setup=before-t,cpu=process_time()-before,advance=stats['net']>=3))


if __name__=='__main__':
    globals()[sys.argv[1]]()
