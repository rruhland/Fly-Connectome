"""CL969. Reconstruct every optical label, response and paired counterfactual."""
from pathlib import Path
from statistics import mean,median
from time import process_time
from unittest.mock import patch
import json
import subprocess
import numpy as np

from . import throw_probe as run
from .throw_probe import ROOT,ROLES,PRIOR,trial,sim,job,arc
from .body_recheck import score
from .fresh_grips_score import partial


def incoming(detections):
    gate = next((d['gate'] for d in detections if d['gate']['verified']),None)
    if not gate:
        return None
    first = gate['continuity'][0]['began']
    points = np.array([[d['gate']['stamp'],*d['ball']] for d in detections if d['ball']])
    moving = points[points[:,0]>=first]
    y = moving[:,2]
    lows = np.flatnonzero((y[1:-1]>y[:-2]) & (y[1:-1]>y[2:]) & (moving[1:-1,0]>=gate['stamp']))+1
    if not len(lows) or lows[0]<4:
        return None
    t,x,y = moving[:lows[0],:3].T
    t = t-t.mean()
    y = y-y.mean()
    u = t-y*(y@t)/(y@y)
    return float(u@(x-x.mean())/(u@u)/median(points[:5,3]))


def check_lesson(r,slope):
    label = r['lesson']
    assert r['estimate'] is None and sum(r['prefix']['origin'])==0
    partial.validate(dict(r,drift=label['drift'],after=label['original']),None,'broad',slope)
    a = incoming(r['detections'])
    if a is None:
        assert label['incoming'] is None
    else:
        np.testing.assert_allclose(label['incoming'],a,atol=1e-8,rtol=0)
    corrected = None if label['drift'] is None else (label['drift']-(label['incoming'] or 0))/slope
    assert label['adjusted']==corrected
    return label


def verify(g):
    start = process_time()
    seq = iter(sim.play.read(run.path(g)))
    slope = json.loads(PRIOR.read_text())['slope']
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    priors = json.loads(trial.prior.STATE.read_text())
    mech = 'alternate' if job.run.alternate(g) else 'original'
    forward = score.audit.prior.verify

    def short(*args):
        with patch.object(sim.motor.long_offer,'LAST',59):
            return forward(*args)
    data = []
    with (job.room.view(g),patch.multiple(job,STATE=trial.prior.STATE,bind=lambda engine,g,k:run.policy(engine,g)),
          patch.object(score.audit.prior,'verify',short),
          patch.object(score.timing.face_response,'packets',lambda r:score.timing.packets(r,cost)),
          job.run.study.control.ceiling.original(job.SCRIPT) as engine,
          subprocess.Popen(['node',str(score.audit.PLANT),mech],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                           text=True) as actuator):
        for teach,key,level,angle,j in run.offers(g):
            seen = {}
            if teach:
                estimates = dict(reset=None)
                lessons = {}
            for k in (('minus','plus') if teach else ROLES):
                row = next(seq)
                score.timing.timing(row,cost)
                speed = {'minus':-.05,'plus':.05}[k] if teach else 0.
                case = (key,level,angle,j,None if teach else estimates[k])
                with run.launch(speed):
                    metric,hold = score.evaluate(row,case,k,engine,actuator,g)
                score.posterior(row,k,priors,True)
                tag = speed,tuple(row['prefix']['origin'])
                ref = seen.setdefault(tag,row)
                assert row['source']==ref['role']
                assert all(row[name]==ref[name] for name in ('trace','detections','contacts','prefix'))
                if teach:
                    label = lessons[k] = check_lesson(row,slope)
                    estimates[k] = label['original']
                    estimates['adjust_'+k] = label['adjusted']
                    if k=='minus':
                        before = row
                    else:
                        assert before['prefix']==row['prefix']
                        for a,b in zip(before['detections'],row['detections']):
                            if a['gate']['stamp']>=0:
                                break
                            assert a==b
                else:
                    assert row['lesson'] is None
                    data.append((k,dict(metric,lessons=lessons),hold))
    assert next(seq,None) is None and actuator.returncode==0
    return data,process_time()-start


def grade(groups,holds):
    contrasts = []
    for r in groups['reset']:
        a,b = (r['lessons'][k] for k in ('minus','plus'))
        if a['original'] is None or b['original'] is None:
            continue
        contrasts.append(dict(seed=r['seed'],group=r['group'],**{k:b[k]-a[k] for k in ('original','adjusted')}))
    scores = {k:dict(score.audit.full.summary(v),error=mean(abs(r['realized']) for r in v),
                     early=sum(r['write'] is not None and r['write']<0 for r in v))
              for k,v in groups.items()}
    def pooled(name):
        # Two alternative lessons for the same eight probes. Average by sign.
        return {field:mean(scores[name+s][field] for s in ('plus','minus'))
                for field in ('pair','triple','all_active','misses','error','early')}
    plain,new = pooled(''),pooled('adjust_')
    room = [sum(d['original'] for d in contrasts if d['group']==g) for g in range(4)]
    def average(k,fn):
        return mean(fn(d[k]) for d in contrasts) if contrasts else None
    signed = average('original',float)
    sep = {k:average(k,abs) for k in ('original','adjusted')}
    checks = dict(coverage=len(contrasts)>=4,confound=signed is not None and signed>=1 and sum(a>0 for a in room)>=3,
                  separate=signed is not None and sep['adjusted']<=.5*sep['original'],
                  pose=new['error']<plain['error'],pairs=new['pair']>plain['pair'],
                  total=new['all_active']>plain['all_active'],permission=not new['early'] and new['misses']<=plain['misses'])
    return dict(scores=scores,plain=plain,adjusted=new,changes=contrasts,signed=signed,separation=sep,
                rooms=room,checks=checks,passed=all(checks.values()),settle=score.audit.comparison.paired_holds(holds,groups))


def main():
    start = process_time()
    groups,waits,holds,cpu = score.base.collect(ROLES,verify,job.room.ROOMS)
    assert not any(waits.values()) and all(len(a)==8 for a in groups.values())
    result = grade(groups,holds)
    files = {Path(__file__),PRIOR,ROOT/'PROTOCOL.md',trial.prior.STATE,score.audit.PLANT,job.pair.host.CAL,
             Path(f'scripts/continual/{job.SCRIPT}.cjs'),*[run.path(g) for g in range(4)],
             *[Path(m.__file__) for m in (run,arc,partial,arc.study,trial,job,job.room,score,arc.drift.eye,
                                          sim.play.desk)]}
    result.update(groups=groups,holds=holds,cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    for k in ('changes','plain','adjusted','signed','separation','checks','cpu'):
        print(k,result[k])


if __name__=='__main__':
    main()
