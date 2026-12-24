"""CL856. Controller, movement and common expiry checks."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from statistics import median
import subprocess
from time import process_time
from unittest.mock import patch
import numpy as np
from . import contact_sensitivity as study

run,source=study.run,study.source
prior=source.prior
ROOT=study.ROOT


def response(row):
    notes=[t['readout'] for t in row['trace'] if t['readout']]
    u=np.array([t['issued'][1:4] for t in row['trace']])
    changes=abs(np.diff(u,axis=0))/run.base.STEP
    hit=row['contacts'][1] if len(row['contacts'])>=2 else None
    return dict(writes=int((changes>0).sum()),limited=int((changes>=8.-1.e-8).sum()),
                second_speed=None if not hit else hit['speed']*1000.,
                second_rise=None if not hit else hit['rise']*1000.,
                delta=[r.get('delta') for r in notes],demand=[r['demand'] for r in notes])


def verify(g):
    start=process_time()
    data=[]
    batch=study.jobs(g)
    old=iter(r for r in study.sim.play.read(run.path(g//3,0))
             if r['role']=='play' and (r['seed']-85401)//3==g)
    new=iter(study.sim.play.read(study.path(g)))
    mech='alternate' if run.alternate(g) else 'original'
    with (run.view(g),patch.object(study.sim.motor.long_offer,'LAST',59),
          run.study.control.calibrated_engine(study.SCRIPT,(d for c,d in batch for k in study.ROLES)) as engine,
          subprocess.Popen(['node',str(source.PLANT),mech],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                           text=True) as actuator):
        for case,d in batch:
            baseline=next(old)
            for role in study.ROLES:
                row=baseline if role=='play' else next(new)
                first=source.comparison.match(row,baseline)
                begin=run.bind(engine,g,role,[])
                view,info=prior.verify(row,*run.arguments(case,role),begin)
                if row['level'] is None:
                    m=dict(seed=row['seed'],allowed=any(t['started'] for t in view['trace']),
                           wrote=any(any(t['issued']) for t in view['trace']),**info)
                    r=None
                else:
                    m=source.full.measure(view,info,g)
                    m.update(movement={k:m[k] for k in ('actual','target')},first_change=first,response=response(row))
                    r=source.hold.audit(row,actuator)
                data.append((role,m,r))
    assert next(old,None) is None and next(new,None) is None and actuator.returncode==0
    return data,process_time()-start


def grade(groups,waits,holds):
    def summary(g):
        records=[t['response'] for t in g if t['gate'] is not None]
        def total(key):
            return sum(t[key] for t in records)
        return dict(changed=sum(t['first_change'] is not None for t in g),
                    limited=total('limited'),writes=total('writes'),
                    speed=median(r['second_speed'] for r in records if r['second_speed'] is not None),
                    rise=median(r['second_rise'] for r in records if r['second_rise'] is not None))
    d=source.comparison.grade(groups,waits,holds,target='fall')
    d.pop('specific')
    d.pop('improved')
    d['summary']={k:summary(v) for k,v in groups.items()}
    d['study']={}
    for role in ('fall','phase'):
        other=d if role=='fall' else source.comparison.grade(groups,waits,holds,target=role)
        contrasts=other['effects']
        a,b=contrasts['play'],contrasts['flat']
        e=other['tests']['play']
        tests=dict(pair=a['pair']['net']>=2,fourth=a['triple']['net']>=1,
                   protected=max(len(a[k]['losses']) for k in ('pair','triple'))<=1,
                   flat=min(b[k]['net'] for k in ('pair','triple'))>=0 and max(b[k]['net'] for k in ('pair','triple'))>0,
                   band=e['band'],permission=e['permission'],moving=e['moving'],settling=e['settling'])
        if role=='fall':
            z=contrasts['constant']
            tests['adapt']=min(z[k]['net'] for k in ('pair','triple'))>=0 and max(z[k]['net'] for k in ('pair','triple'))>0
        d['study'][role]=dict(tests=tests,passed=all(tests.values()),contrasts=contrasts)
    return d


if __name__=='__main__':
    start=process_time()
    groups,waits=({k:[] for k in study.ROLES} for _ in range(2))
    holds=[]
    hashes=source.inputs()
    hashes.update({str(study.path(g)):sha256(study.path(g).read_bytes()).hexdigest() for g in range(6)})
    with ProcessPoolExecutor(3) as pool:
        cpu=0.
        for data,t in pool.map(verify,range(6)):
            cpu+=t
            for k,m,r in data:
                if r is None:
                    waits[k].append(m)
                else:
                    groups[k].append(m)
                    holds.append(r)
    d=dict(grade(groups,waits,holds),hashes=hashes,groups=groups,waits=waits,holds=holds)
    (ROOT/'results.json').write_text(json.dumps(d,separators=(',',':'),allow_nan=False)+'\n')
    print({k:v['tests'] for k,v in d['study'].items()},'CPU',cpu+process_time()-start)
