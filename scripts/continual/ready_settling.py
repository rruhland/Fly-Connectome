"""CL832. Detect continued motion and false quiet under replayed CL830 commands."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import numpy as np
from . import body_level as study, motion_quality

ROOT=Path('artifacts/cl832_ready_settling')
SIGNS=(0,1,-1)
STEP=360/4096


def measure(q,xyz,command):
    assert q.shape==(16,5) and xyz.shape==(16,3)
    distance=lambda x:np.linalg.norm(x,axis=1)
    delta=np.diff(q,axis=0)
    x=np.abs(q-q[-1]).max(axis=1)
    quiet=(abs(delta).max(axis=1)<=STEP+1.e-12)
    idx=next((i for i in range(3,len(q)) if quiet[i-3:i].all()),None)
    later=None if idx is None else float(abs(q[idx:]-q[idx]).max())
    return dict(peak=[float(x[i:].max()) for i in (3,6,9)],
                last=int(np.nonzero(x>.17)[0][-1]) if x.max()>.17 else None,
                offset=float(np.max(abs(q[-1]-command))),
                travel=float(distance(delta).sum()),excess=float(distance(delta).sum()-np.linalg.norm(q[-1]-q[0])),
                turns=[motion_quality.reversals(d*30) for d in delta.T],
                quiet=idx,later=later,renewed=later is not None and later>2*STEP+1.e-12,
                tip=float(distance(np.diff(xyz,axis=0)).sum()),
                tip_late=float(distance(xyz[6:]-xyz[-1]).max()))


def rows(engine):
    expected=json.loads((study.ROOT/'results.json').read_text())['hashes']
    for g in range(4):
        p=study.path(g)
        assert sha256(p.read_bytes()).hexdigest()==expected[str(p)]
        for r in study.sim.play.read(p):
            prep=r['prefix']['prep']
            trace=prep+r['trace']
            u=np.array([v['issued'] for v in trace])
            engine.stdin.write(json.dumps(u.tolist())+'\n')
            engine.stdin.flush()
            replay=json.loads(engine.stdout.readline())
            assert [a[0] for a in replay[SIGNS.index(r['sign'])]]==[v['measured'] for v in trace]
            changes=np.where(np.diff(u[:len(prep)],axis=0,prepend=0.).any(axis=1))[0]
            end=int(changes[-1]) if len(changes) else 0
            stop=next((j for j,v in enumerate(trace) if v.get('stopped')),None)
            for sign,data in zip(SIGNS,replay,strict=True):
                q,xyz=map(np.asarray,zip(*data))
                for phase,i in [('prep',end),('play',stop)]:
                    row=dict(phase=phase,role=r['role'],sign=sign,original=r['sign'],seed=r['seed'],
                             wait=r['level'] is None,changed=bool(len(changes)),start=i)
                    if i is not None and i+15<len(q):
                        assert np.all(u[i:i+16]==u[i])
                        row.update(measure(q[i:i+16],xyz[i:i+16],u[i]))
                    yield row


def scores(records):
    def eligible(r):
        return 'travel' in r and (r['phase']=='prep' or not r['wait'])
    common=set.intersection(*[{r['seed'] for r in records if r['role']==k and
                               r['phase']=='play' and eligible(r)} for k in study.ROLES])
    def summarize(group):
        def extreme(k):
            vals=[(r[k],r['seed']) for r in group if r[k] is not None]
            return max(vals) if vals else (None,None)
        return dict(n=len(group),changed=sum(v['changed'] for v in group),
                    quiet=sum(v['quiet'] is not None for v in group),
                    renewed=sum(v['renewed'] for v in group),reversed=sum(bool(sum(v['turns'])) for v in group),
                    turns=np.sum([v['turns'] for v in group],axis=0).tolist(),
                    peak=np.max([v['peak'] for v in group],axis=0).tolist() if group else [],
                    worst={k:list(extreme(k)) for k in ('offset','last','travel','excess','later','tip','tip_late')})
    return dict(common=sorted(common),groups={k:{name:{
        phase:summarize([r for r in records if r['role']==k and eligible(r)
                         and r['sign']==(r['original'] if sign is None else sign)
                         and (r['phase']==phase or (phase=='common' and r['phase']=='play' and r['seed'] in common))])
        for phase in ('prep','play','common')} for name,sign in zip(('original','quiet','positive','negative'),(None,*SIGNS))}
        for k in study.ROLES},any_renewed=any(v.get('renewed') for v in records))


if __name__=='__main__':
    import resource
    from time import process_time
    start=process_time()
    with subprocess.Popen(['node','scripts/continual/ready_settling.cjs'],text=True,
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as engine:
        data=list(rows(engine))
    assert engine.returncode==0
    result=dict(scores(data),rows=data)
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    child=resource.getrusage(resource.RUSAGE_CHILDREN)
    print(result['common'],result['any_renewed'],'CPU',process_time()-start+child.ru_utime+child.ru_stime)
