"""CL854. Reissue every episode, reconstruct posterior weights and score restorations."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import process_time
from unittest.mock import patch
import numpy as np
from scipy.special import softmax
from . import response_recall as run, response_controls_score as comparison

ROOT,ROLES=run.ROOT,run.ROLES
hold,full,prior=comparison.hold,comparison.full,comparison.prior
PLANT=Path('scripts/continual/recall_plant.cjs')


def check_models(row,episodes):
    """Independent dense solves directly from public histories, one solve per read."""
    mode=row['role']
    if mode in ('play','fixed'):
        return
    sources=[s for s in episodes if np.any(s['gram'])]
    choices=[[]]
    if mode=='pool':
        choices=[sources]
    if mode in ('recall','wrong'):
        choices.extend([s] for s in sources)
    count=len(choices)
    gram=np.broadcast_to(.25*np.eye(8),(count,3,8,8)).copy()
    rhs=np.broadcast_to(.25*run.base.PRIOR,(count,3,8)).copy()
    for i,group in enumerate(choices):
        for s in group:
            for a,k in ((gram,'gram'),(rhs,'rhs')):
                a[i]+=np.roll(s[k],-1 if mode=='wrong' else 0,axis=0)
    logp=np.log([.5]+[.5/(count-1)]*(count-1) if count>1 else [1.])
    raw=row['prefix']['prep']+row['trace']
    measurements=[dict(measured=[0,*t['encoder'],0],issued=t['issued']) for t in raw]
    x,y=run.base.history(measurements)
    for i,(features,label) in enumerate(zip(x,y,strict=True)):
        if np.any(features):
            w0=np.linalg.solve(gram,rhs[...,None])[...,0]
            b=np.broadcast_to(features,rhs.shape)
            v=1+np.sum(np.linalg.solve(gram,b[...,None])[...,0]*b,axis=2)
            errors=label-np.sum(w0*b,axis=2)
            logp+=(-.5*np.log(v)-2.5*np.log1p((errors/(1.5*run.base.STEP))**2/(4*v))).sum(axis=1)
            gram+=features[:,:,None]*features[:,None,:]
            rhs+=features*label[:,None]
        t=raw[i+1]
        if 'mass' not in t:
            continue
        p=softmax(logp)
        np.testing.assert_allclose(t['mass'],p,rtol=0,atol=1.e-9)
        if t['readout']:
            w=np.linalg.solve(gram,rhs[...,None])[...,0]
            np.testing.assert_allclose(t['readout']['weights'],np.einsum('i,ijk->jk',p,w),rtol=0,atol=1.e-9)


def route(row,stored):
    active=[t for t in row['trace'] if t['readout']]
    def inspect(t):
        p=t['mass']
        return dict(fresh=p[0],previous=max(range(len(p)),key=lambda i:p[i]),mass=p)
    return dict(seed=row['seed'],sources=stored,ready=inspect(row['trace'][0]),
                first=inspect(active[0]) if active else None,last=inspect(row['trace'][-1]))


def workers(job):
    start=process_time()
    stream,slot=job
    jobs=list(run.tasks(stream))
    roles=run.roles(slot)
    histories={k:[] for k in roles}
    ids={k:[] for k in roles}
    results=[]
    seq=iter(run.sim.play.read(run.path(stream,slot)))
    with ExitStack() as stack:
        engines=[stack.enter_context(subprocess.Popen(['node',str(PLANT),name],stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE,text=True)) for name in ('original','alternate')]
        motor=stack.enter_context(run.study.control.calibrated_engine(run.SCRIPT,(d for _,_,d in jobs for k in roles)))
        for g,case,d in jobs:
            with run.view(g),patch.object(run.sim.motor.long_offer,'LAST',59):
                for role in roles:
                    row=next(seq)
                    series=histories[role]
                    check_models(row,series)
                    view,info=prior.verify(row,*run.arguments(case,role),run.bind(motor,g,role,series))
                    state=route(row,ids[role].copy())
                    s=run.validate_packets(row)
                    series.append(s)
                    if np.any(s['gram']):
                        ids[role].append(row['seed'])
                    if row['level'] is None:
                        m=dict(seed=row['seed'],allowed=any(t['started'] for t in view['trace']),
                               wrote=any(any(t['issued']) for t in view['trace']),**info)
                        record=None
                    else:
                        record=hold.audit(row,engines[run.alternate(g)])
                        m=full.measure(view,info,g)
                        m.update(movement={k:m[k] for k in ('actual','target')},stream=stream,visit=g%3)
                    results.append((role,m,record,state))
    assert next(seq,None) is None and all(e.returncode==0 for e in engines)
    return results,process_time()-start


def inputs():
    p=ROOT/'calibration.json.gz'
    calibration=run.sim.play.read(p)
    hashes=calibration['hashes']
    for k,v in hashes.items():
        assert sha256(Path(k).read_bytes()).hexdigest()==v
    hashes[str(p)]=sha256(p.read_bytes()).hexdigest()
    for i in run.STREAMS:
        rec=calibration['records'][9*i:9*i+9]
        assert run.study.infer(rec)==calibration['predictions'][9*i:9*i+9]
        content={}
        for j in (0,1):
            path=run.path(i,j)
            hashes[str(path)]=sha256(path.read_bytes()).hexdigest()
            for row in run.sim.play.read(path):
                content[row['seed'],row['role']]=row
        for t in rec:
            seed=t['seed']
            for k in ROLES:
                row=content[seed,k]
                change=comparison.match(row,content[seed,'reset'])
                if seed==rec[0]['seed'] and k in ('recall','wrong','pool'):
                    assert change is None
    return hashes


def grade(groups,waits,holds):
    d=comparison.grade(groups,waits,holds,target='recall')
    visits=[{k:full.summary([r for r in rows if r['visit']==i]) for k,rows in groups.items()} for i in range(3)]
    effects=d['effects']
    e=effects['reset']
    a=d['tests']['reset']
    restored=visits[-1]
    tests=dict(pair=e['pair']['net']>=2 and e['pair']['drop_best']>0,fourth=e['triple']['net']>=1,
               displacement=max(len(e[k]['losses']) for k in ('pair','triple'))<=1,
               band=a['band'],permission=a['permission'],moving=a['moving'],settling=a['settling'],
               restored=all(restored['recall'][k]>=restored['reset'][k] for k in ('pair','triple')))
    for ref in ('pool','wrong'):
        tests[ref]=min(effects[ref][k]['net'] for k in ('pair','triple'))>=0 and max(
                effects[ref][k]['net'] for k in ('pair','triple'))>0
    # The control screen above has a different scope from the original CL851 thresholds.
    d.pop('specific')
    d.pop('improved')
    return dict(d,visits=visits,screen=tests,passed=all(tests.values()))


def report():
    start=process_time()
    hashes=inputs()
    groups,waits,routes=({k:[] for k in ROLES} for _ in range(3))
    holds=[]
    with ProcessPoolExecutor(4) as pool:
        cpu=0.
        for rows,c in pool.map(workers,[(s,i) for s in run.STREAMS for i in range(2)]):
            cpu+=c
            for k,m,r,history in rows:
                if r is None:
                    waits[k].append(m)
                else:
                    groups[k].append(m)
                    holds.append(r)
                routes[k].append(history)
    data=grade(groups,waits,holds)
    result=dict(data,groups=groups,waits=waits,routes=routes,holds=holds,hashes=hashes)
    (ROOT/'results.json').write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
    print(data['screen'],'CPU',cpu+process_time()-start)


if __name__=='__main__':
    report()
