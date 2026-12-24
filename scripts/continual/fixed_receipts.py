"""CL822. Motion after expiry under equal commands and different perturbations."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import process_time
import subprocess

import numpy as np
from . import motion_tail as study, departure_clock as reference, motion_quality as metric

ROOT=Path('artifacts/cl822_fixed_receipts')
base=study.prior.base
ROLES=('departure',*study.ROLES)
SIGNS=(0,1,-1)


def motion(q,u,stop):
    t=np.arange(len(q))/30
    all_axes=metric.score(t,q,metric.AXES)['arm']
    # Each read precedes its write. A hold at j leaves the target unchanged
    # through the read at j+1. Exclude intervals preceding the first change.
    changed=np.diff(u,axis=0)!=0
    held=(~changed)&np.maximum.accumulate(changed,axis=0)
    travel=np.where(held[:-1],np.abs(np.diff(q[1:],axis=0)),0.).sum(axis=0)
    out=dict(speed=all_axes['speed'],jerk=all_axes['jerk_per_speed'],
             reversals=all_axes['reversals']/all_axes['active_s'] if all_axes['active_s'] else None,
             held=travel.tolist(),intervals=held[:-1].sum(axis=0).tolist(),stop=stop)
    if stop is None or stop+6>=len(q):
        return out
    assert stop>0 and not changed[stop-1:].any()
    delta=np.diff(q[stop:stop+7],axis=0)
    path=np.linalg.norm(delta,axis=1)
    return dict(out,early=float(path[:3].sum()),late=float(path[3:].sum()),
                total=float(path.sum()),turns=[metric.reversals(x*30) for x in delta.T],
                axis=np.abs(delta).sum(axis=0).tolist(),late_axis=np.abs(delta[3:]).sum(axis=0).tolist())


def records(g,engine):
    def read(source):
        p=source.path(g)
        assert sha256(p.read_bytes()).hexdigest()==json.loads((source.ROOT/'results.json').read_text())['hashes'][str(p)]
        return {(r['seed'],r['role']):r for r in base.sim.play.read(p)}
    all_rows={**read(study),**read(reference)}
    for parent,key,level,*_ in base.cases(g):
        for role in ROLES:
            r=all_rows[key['seed'],role]
            assert r['previous']==parent['seed']
            prior=[v['issued'] for v in parent['prefix']['prep']+parent['trace']+r['recovery']]
            u=[v['issued'] for v in r['trace']]
            engine.stdin.write(json.dumps(dict(prior=prior,offer=u,swap=r['swap']))+'\n')
            engine.stdin.flush()
            replay=json.loads(engine.stdout.readline())
            assert replay[SIGNS.index(r['sign'])]==[v['measured'] for v in r['trace']]
            stop=next((i for i,v in enumerate(r['trace']) if v['stopped']),None)
            if level is None:
                assert all(v==r['origin'] for v in u)
            for q,sign in zip(replay,SIGNS,strict=True):
                yield dict(seed=r['seed'],role=role,wait=level is None,original=r['sign'],sign=sign,
                           **motion(np.array(q),np.array(u),stop))


def summarize(rows):
    def med(a,k):
        vals=[r[k] for r in a if r[k] is not None]
        return median(vals) if vals else None
    complete={r['seed'] for r in rows if not r['wait']} - {r['seed'] for r in rows if 'early' not in r}
    def stats(a):
        paired=[r for r in a if r['seed'] in complete]
        return dict(n=len(a),matched=len(paired),moving=sum(r['speed'] is not None for r in a),
                    held=sum(sum(r['held']) for r in a),intervals=sum(sum(r['intervals']) for r in a),
                    **{k:med(a,k) for k in ('speed','jerk','reversals')},
                    **{k:med(paired,k) for k in ('early','late','total')},
                    worst=max((r['total'] for r in paired),default=None),
                    reversed=sum(bool(sum(r['turns'])) for r in paired),
                    **{k:np.sum([r[k] for r in paired],axis=0).tolist() if paired else None
                       for k in ('axis','late_axis','turns')})
    return {role:{name:stats([r for r in rows if r['role']==role and r['wait']==wait and
                              r['sign']==(r['original'] if sign is None else sign)])
                  for sign,name,wait in [(None,'observed',False),(0,'quiet',False),(1,'positive',False),
                                         (-1,'negative',False),(None,'waits',True)]} for role in ROLES}


if __name__=='__main__':
    import resource
    start=process_time()
    with subprocess.Popen(['node','scripts/continual/fixed_receipts.cjs'],text=True,
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as engine:
        rows=[r for g in range(4) for r in records(g,engine)]
    assert engine.returncode==0
    scores=summarize(rows)
    (ROOT/'results.json').write_text(json.dumps(dict(scores=scores,rows=rows),indent=2,allow_nan=False)+'\n')
    child=resource.getrusage(resource.RUSAGE_CHILDREN)
    print('CPU',process_time()-start+child.ru_utime+child.ru_stime)
