"""CL981. Verify image-conditioned retrieval, preparation, direct control and outcomes."""
import json
import math
from pathlib import Path
from statistics import mean
import subprocess
from time import process_time
from unittest.mock import patch
import numpy as np

from . import mount_play as run,throw_probe_score as check,paired_turns as paired
from .mount_play import learn,job,sim,trial,PRIOR,ROOT,ROLES
from .body_recheck import score


def rebuild(x,entries,k,model):
    if not x or k=='zero':
        return 0.,0.
    prior = float(np.dot(model['fallback'],[1,*x[:2]]))
    weights,values = [],[]
    for old,label in entries:
        diff = np.subtract(x,old)
        d = diff[2:].copy()
        if k!='raw':
            d -= diff[0]*np.asarray(model['projection'])
        weight = math.exp(-float(np.einsum('i,ij,j',d,model['precision'],d))/2)
        weights.append(weight)
        values.append(label+model['slope']*(x[0]-old[0]))
    confidence = max(weights,default=0.)
    if not entries or k=='fixed':
        return prior,confidence
    if k=='first':
        return next((y for w,y in zip(weights,values) if w>=math.exp(-2)),prior),confidence
    if k=='pooled':
        return mean(values),confidence
    if k=='latest':
        return values[-1],confidence
    return float(np.average([prior,*values],weights=[1-confidence,*weights])),confidence


def validate(r,x,k,model,slope,entries,cache):
    assert r['x']==x and r['role']==k and r['stored']==len(entries)
    estimate,weight = rebuild(x,entries,k,model)
    assert math.isclose(estimate,r['estimate'],abs_tol=1e-10,rel_tol=0.)
    tag = run.target(estimate)
    assert r['prefix']['origin']==[0.,*([tag*360/4096]*3),0.]
    ref = cache.setdefault(tag,r)
    assert ref['role']==r['source']
    assert all(ref[q]==r[q] for q in ('trace','detections','contacts','prefix'))
    virtual = dict(r,estimate=None,prefix=dict(origin=[0.]*5,prep=[dict(issued=[0.]*5)]))
    lesson = check.check_lesson(virtual,slope)
    assert r['drift']==lesson['drift']
    if r['level'] is None:
        assert lesson['adjusted'] is None
    if x and lesson['adjusted'] is not None:
        entries.append((x,lesson['adjusted']-sum(r['prefix']['prep'][-1]['issued'])))
    return weight


def verify(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    rows = iter(sim.play.read(run.path(g)))
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    priors = json.loads(trial.prior.STATE.read_text())
    model = json.loads(learn.MODEL.read_text())
    slope = json.loads(PRIOR.read_text())['slope']
    mech = 'alternate' if job.run.alternate(g) else 'original'
    records = []
    memory = {k:[] for k in ROLES}
    with (patch.multiple(job,STATE=trial.prior.STATE,bind=lambda engine,g,k:run.policy(engine,g)),
          patch.object(score.timing.face_response,'packets',lambda r:score.timing.packets(r,cost)),
          job.run.study.control.ceiling.original(job.SCRIPT) as engine,
          subprocess.Popen(['node',str(score.audit.PLANT),mech],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                           text=True) as actuator):
        for (key,level,angle,j),place,wrist in run.offers(g):
            cache = {}
            batch = {k:next(rows) for k in ROLES}
            with learn.view(g,key,place,wrist):
                x = learn.observe(key,level,angle)
                comparison = [paired.extract(batch[k]) for k in ('recall','fixed')]
                n = min(map(len,comparison))
                for k,r in batch.items():
                    w = validate(r,x,k,model,slope,memory[k],cache)
                    case = key,level,angle,j,r['estimate']
                    score.timing.timing(r,cost)
                    metric,hold = score.evaluate(r,case,k,engine,actuator,g)
                    # Every role learns body response. Only the wrist prior can be fixed.
                    metric.update(prediction=score.posterior(r,'broad',priors,True),source=r['source'],
                                  confidence=w,observed=bool(x),stored=r['stored'],drift=r['drift'])
                    if k in ('recall','fixed') and n:
                        block = paired.extract(r)
                        metric['windows'] = dict(matched=paired.measure(block[:n],'measured'),
                                                 full=paired.measure(block,'measured'))
                    records.append((k,metric,hold))
    assert actuator.returncode==0 and next(rows,None) is None
    return records,process_time()-start


def grade(groups,waits,holds,*,count=8,reference="pooled",contrast="raw",pairs=3,fourths=2):
    def subset(indices,level=None):
        rows = {k:[r for r in v if r['offer'] in indices and (level is None or r['level']==level)]
                for k,v in groups.items()}
        scores = {k:dict(score.audit.full.summary(v),tilt=mean(abs(r['realized']) for r in v),
                         missing=sum(not r['observed'] for r in v),preparation=mean(r['prep_path'] for r in v))
                  for k,v in rows.items()}
        common = score.audit.full.strongest([r for v in rows.values() for r in v])
        differences = {k:score.audit.full.compare(rows['recall'],rows[k],common) for k in rows if k!="recall"}
        return dict(scores=scores,changes=differences)
    later = [j for j in range(count) if j not in (0,2)]
    parts = {k:subset(v) for k,v in dict(all=range(count),cold=[0],new=[0,2],later=later,returning=range(4,count,2),
                                          consecutive=range(1,count,2)).items()}
    parts.update(weak=subset(range(count),.74),strong=subset(range(count),.83))
    motion = {k:score.audit.prior.audit.panel_score.summary([dict(r,**r['movement']) for r in v])
              for k,v in groups.items()}
    windows = {m:{k:paired.totals([r['windows'][m] for r in groups[k] if 'windows' in r])
                  for k in ('recall','fixed')} for m in ('matched','full')}
    new = [a['seed'] for a,b in zip(groups['recall'],groups['fixed'],strict=True)
           if a['gate'] is None and b['gate'] is not None]
    d = parts['later']['changes']
    def better(k):
        return d[k]['pair']['net']>=pairs and d[k]['triple']['net']>=fourths and d[k]['active']['drop_best']>0
    a,b = windows['matched'].values()
    assert a['seconds']==b['seconds']
    checks = dict(fixed=better('fixed'),
                  returning=parts['returning']['changes']['latest']['pair']['net']>=0,
                  motion=a['turns']<=1.1*b['turns'] and a['jerk']<=1.1*b['jerk'],
                  release=not new and not motion['recall']['early'] and
                          not any(v['allowed'] or v['wrote'] for v in waits['recall']))
    checks[reference] = better(reference)
    credit = {k:d[k]['pair']['net']>0 and d[k]['active']['drop_best']>0 for k in (contrast,'first')}
    return dict(parts=parts,checks=checks,advance=all(checks.values()),new_misses=new,motion=motion,
                windows=windows,credit=credit,settle=score.audit.comparison.paired_holds(holds,groups))


def main():
    start = process_time()
    archive = learn.ROOT/'results.json'
    old = json.loads(archive.read_text())
    assert all(score.base.digest(k)==v for k,v in old['pins'].items())
    groups,waits,holds,cpu = score.base.collect(ROLES,verify,job.room.ROOMS)
    assert all(len(v)==32 for v in groups.values()) and all(len(v)==4 for v in waits.values())
    result = grade(groups,waits,holds)
    files = {archive,Path(__file__),ROOT/'PROTOCOL.md',PRIOR,learn.MODEL,job.pair.host.CAL,trial.prior.STATE,
             *[run.path(g) for g in range(4)],*[Path(m.__file__) for m in
             (run,learn,check,run.throw,trial,paired,score,job,job.room,run.scene)]}
    result.update(groups=groups,holds=holds,waits=waits,cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['checks'],result['new_misses'],result['credit'],result['cpu'])
    for name,p in result['parts'].items():
        print(name,[(k,v['pair'],v['triple'],v['all_active'],v['misses'],round(v['tilt'],2))
                    for k,v in p['scores'].items()])


if __name__=='__main__':
    main()
