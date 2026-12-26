"""CL1593. Separate shared losses, paid alternatives and movement cost."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import drive_swap as model,signed_response_archive as archive

ROOT = model.ROOT
NAMES = [f'{a}/{b}' for a,b in model.ROLES]


def compact(row):
    n = min(row['steps'])
    u = np.array(row['rates'])[:,:n-1]
    q = np.array(row['q'])[:,:n]
    assert np.all(abs(u)<=.8) and np.all(u[:,46:]==0.)
    first = []
    for i in range(len(u)):
        delta = np.flatnonzero((u[i]!=u[0]).any(axis=1))
        k = int(delta[0]) if len(delta) else None
        first.append(k)
        np.testing.assert_array_equal(q[i,:k+1 if k is not None else n],q[0,:k+1 if k is not None else n])
    command = abs(np.diff(u,axis=1)).sum((1,2))
    joint = abs(np.diff(q,n=2,axis=1)).sum((1,2))*60
    travel = abs(np.diff(q,axis=1)).sum((1,2))
    separation = np.linalg.norm(q-q[:1],axis=2).max(1)
    reversal = np.diff(q,axis=1)
    moving = abs(reversal)>.001
    turns = ((reversal[:,1:]*reversal[:,:-1]<0)&moving[:,1:]&moving[:,:-1]).sum((1,2))
    return dict({k:row[k] for k in ('panel','game','id','leg','wins','hit','ms')},first=first,
                command=command.tolist(),joint=joint.tolist(),travel=travel.tolist(),
                gap=separation.tolist(),turns=turns.tolist())


def summarize(rows):
    w = np.array([r['wins'] for r in rows])
    hit = np.array([r['hit'] for r in rows])
    legal = w[:,0]
    safe = w.all(1)
    original,steady = legal[:,0],safe[:,0]
    any_legal,any_safe = legal.any(1),safe.any(1)
    intact = [a==b for a,b in model.ROLES]
    fault = ~original
    def support(mask):
        return dict(n=int(mask.sum()),launches=len({r['id'] for r,take in zip(rows,mask,strict=True) if take}))
    upper = dict(faults=support(fault),misses=support(~hit[:,0]),
        touch=support(~hit[:,0]&hit.any(1)),saved=support(fault&any_legal),
        stable=support(fault&any_safe),strict=support(~w[:,:,0].any(1)&any_safe),
        from_miss=support(~hit[:,0]&any_legal),stable_from_miss=support(~hit[:,0]&any_safe),
        cross_only=support(fault&any_legal&~legal[:,intact].any(1)),
        stable_cross_only=support(fault&any_safe&~safe[:,intact].any(1)),
        shared_fault=support(~any_legal),shared_miss=support(~hit.any(1)),
        shared_legal=support(legal.all(1)),unstable_to_stable=support(~steady&any_safe))
    roles = {}
    for i,name in enumerate(NAMES):
        won,stable = legal[:,i],safe[:,i]
        roles[name] = dict(legal=w[:,:,i].sum(0).tolist(),stable=int(stable.sum()),hit=int(sum(hit[:,i])),
            saved=int(sum(won&fault)),lost=int(sum(~won&original)),stable_saved=int(sum(fault&stable)),
            stable_new=int(sum(stable&~steady)),stable_lost=int(sum(~stable&steady)),
            changed=sum(r['first'][i] is not None for r in rows),
            onset=sum(r['first'][i]==0 for r in rows),
            gap_median=float(np.median([r['gap'][i] for r in rows])),
            **{k:float(np.mean([r[k][i] for r in rows])) for k in ('command','joint','travel','turns')})
    times = np.array([r['ms'] for r in rows])
    return dict(count=len(rows),roles=roles,available=upper,
                ms=np.percentile(times,[50,99,100],axis=0).tolist(),late=(times>1000/60).sum(0).tolist())


def passed(stats):
    training = stats['909']['available']
    later = stats['transfer']['available']
    return training['saved']['n']>=2 and training['stable']['n']>=1 and later['saved']['n']>=2


def run():
    start = process_time()
    path = ROOT/'trials.json.gz'
    trials = archive.read(path)
    assert all(archive.digest(k)==h for k,h in trials['pins'].items())
    assert trials['roles']==list(map(list,model.ROLES))
    rows = [compact(r) for r in trials['rows']]
    stats = {'all':summarize(rows),'transfer':summarize([r for r in rows if r['panel']!=909])}
    for panel,n in ((909,141),(914,101),(1102,109)):
        cohort = [r for r in rows if r['panel']==panel]
        assert len(cohort)==n
        stats[str(panel)] = summarize(cohort)
    assert {r['id'] for r in rows if r['panel']==909}.isdisjoint(
            {r['id'] for r in rows if r['panel']!=909})
    files = (path,Path(__file__),Path(archive.__file__),Path(model.__file__))
    pins = {str(p.resolve().relative_to(Path.cwd())):archive.digest(p) for p in files}
    result = dict(stats=stats,rows=rows,roles=NAMES,pins=pins,learning=passed(stats),
                  cpu=process_time()-start,native_cpu=trials['cpu'])
    (ROOT/'results.json').write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
    print(result['learning'],result['cpu'],result['native_cpu'])
    for name,group in stats.items():
        print(name,{k:v['n'] for k,v in group['available'].items()})


if __name__=='__main__':
    run()
