"""CL851. Existing camera history, new response controls and shared verification."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import clock_ends_score as previous

run=previous.run
study,sim=run.study,run.sim
panel=study.panel
ROOT=Path('artifacts/cl851_response_controls')
SOURCE=previous.ROOT/'results.json'
SCRIPT='response_controls'
EXTRA=('rotate','fixed','confidence')
BASE=('carry','frozen')
PRIOR=np.array([0,.25,.5,.25,0.,0.,0.,0.])
STEP=360/4096


def history(ticks):
    u,q=(np.array([t[name][1:4] for t in ticks]) for name in ('issued','measured'))
    # CL703 records pre-quantization simulator readings separately from
    # the 4096-count public encoders. Convert before fitting.
    q=np.floor(q/STEP+.5)*STEP
    v=np.diff(u,axis=0,prepend=0.)
    x=np.lib.stride_tricks.sliding_window_view(np.pad(v[:-1],((7,0),(0,0))),8,axis=0)[:,:,::-1]
    return x,np.diff(q,axis=0)


def fit(records):
    x,y=(np.concatenate(a) for a in zip(*[history(r) for r in records],strict=True))
    gram=np.einsum('tai,taj->aij',x,x)
    rhs=np.einsum('tai,ta->ai',x,y)
    w=np.linalg.solve(gram+.25*np.eye(8),(rhs+.25*PRIOR)[...,None])[...,0]
    return dict(taps=w.tolist(),gram=gram.tolist(),rhs=rhs.tolist(),n=len(x))


def donor():
    old=json.loads((panel.ROOT/'results.json').read_text())
    hashes={}
    rows=[]
    for g in range(6):
        p=panel.path(g)
        hashes[str(p)]=sha256(p.read_bytes()).hexdigest()
        assert hashes[str(p)]==old['hashes'][str(p)]
        rows.extend(r for r in sim.play.read(p) if r['level'] is not None and r['role']=='body')
    assert len(rows)==18
    return dict(fit([r['prefix']['prep']+r['trace'] for r in rows]),hashes=hashes,seeds=[r['seed'] for r in rows])


def bind(engine,role,template):
    def tick(header,sample):
        if header is not None:
            header=dict(header,variant=role,frozen=role=='frozen',template=template)
        return engine(header,sample)
    return tick


def path(g):
    return ROOT/f'part-{g}.json.gz'


def jobs(g,roles):
    for source,args,delivery in run.cases(g):
        if source['role']=='carry':
            for role in roles:
                yield source,(*args[:4],role,args[5]),delivery


def issue(args,begin,engine,model,last):
    key,level,angle,j,role,estimate=args
    prefix=panel.study.start(begin,key,estimate)
    with panel.study.ready.prepared(angle,level,prefix),patch.object(sim.motor.long_offer,'LAST',last):
        r=sim.motor.offer(key,role,model,lambda header,obs:engine(None,obs))
    return dict(r,level=level,angle=angle,offer=j,prefix=prefix,estimate=estimate)


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    model=sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    batch=list(jobs(g,EXTRA))
    template=json.loads((ROOT/'donor.json').read_text())['taps']
    rows=[]
    with study.view(g),study.control.calibrated_engine(SCRIPT,(d for _,_,d in batch)) as engine:
        for base,args,d in batch:
            key,level,_,j,role,_=args
            r=issue(args,bind(engine,role,template),engine,model,59 if level is None else 239)
            if level is not None and r['end'] is None:
                with study.control.calibrated_engine(SCRIPT,iter([d])) as more:
                    long=issue(args,bind(more,role,template),more,model,899)
                run.base.compare(r,long)
                r=long
            assert base['prefix']==r['prefix']
            rows.append(r)
            print(g,j,role,flush=True)
    sim.play.save(path(g),rows)
    return process_time()-start


if __name__=='__main__':
    start=process_time()
    run.check_source()
    (ROOT/'donor.json').write_text(json.dumps(donor(),indent=2,allow_nan=False)+'\n')
    with ProcessPoolExecutor(4) as pool:
        print('Generation CPU',sum(pool.map(generate,study.SETTINGS))+process_time()-start)
