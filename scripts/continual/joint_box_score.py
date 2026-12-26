"""CL1133. Independent pitch reconstruction and paired movement comparisons."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from . import changed_ball_score as baseline, first_write_frontier as linear, joint_box as run
from .changed_ball_score import sim,base,matched,stats

STEP = linear.STEP


def bounds(origin,previous):
    low = np.maximum(-34*STEP,origin-34*STEP)-previous
    high = np.minimum(34*STEP,origin+34*STEP)-previous
    return np.maximum(low,-8*STEP),np.minimum(high,8*STEP)


def control(prefix,origin,taps):
    t = prefix[-1]
    v = t['readout']
    prev = np.array(prefix[-2]['issued'][1:4])
    limits = bounds(origin,prev)
    lo,hi = limits
    np.testing.assert_array_equal(np.column_stack(limits),v['limits'])
    p,a = linear.linearize(prefix,origin,taps,v['h'])
    # Integrate out every unissued component in one independent normal equation.
    scale = np.array([.35,32,32,32,32])
    design = (a/STEP)/scale[:,None]
    target = (np.r_[v['aim'],np.repeat(1000*v['demand'],4)]-p)/scale
    gram = np.eye(design.shape[1])+design.T@design
    mu = np.linalg.solve(gram,design.T@target)[:3]
    precision = np.linalg.inv(np.linalg.inv(gram)[:3,:3])
    np.testing.assert_allclose(mu,v['unbounded'],atol=1e-8,rtol=0)
    change = np.array(v['change'])
    assert np.all(change>=lo-1.e-9) and np.all(change<=hi+1.e-9)
    gradient = precision@(change-mu)
    assert np.max(abs(change-np.clip(change-gradient,lo,hi)))<1e-7
    issued = np.array(t['issued'][1:4])-prev
    np.testing.assert_array_equal(issued,STEP*np.floor(.5+change/STEP))
    independent = STEP*np.floor(.5+np.clip(mu,lo,hi)/STEP)
    return dict(tick=t['i'],h=v['h'],clipped=bool(np.any((mu<lo)|(mu>hi))),
                changed=bool(np.any(issued!=independent)),delta=float(sum(issued-independent)/STEP))


def examine(history):
    taps = linear.kernels(json.loads(linear.FILTERS.read_text()))
    out = {}
    for row in history:
        trace = row['trace']
        origin = np.array(row['prefix']['origin'][1:4])
        out[row['seed']] = [control(trace[:j+1],origin,taps) for j,t in enumerate(trace) if t['readout']]
    return out


def verify(g):
    start = process_time()
    with patch.multiple(baseline,run=run,ROLES=run.ROLES):
        records,writes,_ = baseline.verify(g)
    rows = sim.play.read(run.path(g))
    checks = {k:examine([r for r in rows if r['role']==k]) for k in run.ROLES}
    return records,writes,checks,process_time()-start


def decision(contrasts,scores):
    c = contrasts['recall']
    changes = c['changes']
    motion = c['motion']
    return dict(gain=all(changes[k]['drop_best_group']>0 for k in ('pair','active')),
                learning=all(contrasts['learning']['changes'][k]['net']>0 for k in ('pair','active')),
                retention=not changes['second']['losses'],starts=not c['new_misses'],
                settled=set(scores['new_recall']['sustained'])<=set(scores['recall']['sustained']),
                smooth=all(motion['new_recall'][k]<=1.1*motion['recall'][k] for k in ('jerk','fast')))


def main():
    start = process_time()
    previous = run.old.ROOT/'results.json'
    data = json.loads(previous.read_text())
    roles = run.ROLES
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),Path(linear.__file__),
             linear.FILTERS,run.ROOT/'PROTOCOL.md',previous,*map(Path,data['pins']),
             *[run.path(g) for g in range(4)]}
    groups,waits = ({k:data[field][k] for k in roles} for field in ('groups','waits'))
    holds = [h for h in data['holds'] if h['role'] in roles]
    traces,updates,cpu,checks = {},[],0.,[]
    with ProcessPoolExecutor(4) as pool:
        for g,(records,writes,test,elapsed) in enumerate(pool.map(verify,range(4))):
            for role,r,h in records:
                k = 'new_'+role
                r['role'] = k
                if h is None:
                    waits.setdefault(k,[]).append(r)
                else:
                    groups.setdefault(k,[]).append(r)
                    holds.append(dict(h,role=k))
            for module,tag in ((run.old,''),(run,'new_')):
                for r in sim.play.read(module.path(g)):
                    if r['role'] in roles:
                        traces[tag+r['role'],r['seed']] = r
            updates.append(writes)
            checks.append(test)
            cpu += elapsed
            print('Verified',g,flush=True)
    scores = {k:dict(stats(rows,waits[k]),phases=baseline.phases(rows)) for k,rows in groups.items()}
    comparisons = {k:matched.contrast('new_'+k,k,groups,traces,waits) for k in roles}
    comparisons['learning'] = matched.contrast('new_recall','new_shared',groups,traces,waits)
    tests = decision(comparisons,scores)
    d = dict(statistics=scores,updates=updates,control=checks,contrasts=comparisons,
             checks=tests,passed=all(tests.values()))
    base.save(run.ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['all'])
    print(tests,d['cpu'])


if __name__=='__main__':
    main()
