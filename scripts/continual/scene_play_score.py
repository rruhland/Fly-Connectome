"""CL972. Rebuild view-specific recall and replay each launch and response."""
import json
from pathlib import Path
from statistics import mean,median
import subprocess
from time import process_time
from unittest.mock import patch

from . import scene_play as run, fresh_grips_score as prior, throw_probe_score as check
from .scene_play import ROOT,ROLES,PRIOR,job,sim,trial,vision,pilot
from .body_recheck import score


def history(g,rows):
    """Reconstruct each prediction before adding anything from the new flight."""
    slope = json.loads(PRIOR.read_text())['slope']
    offsets = {k:[] for k in ROLES}
    arcs = {k:[] for k in ROLES}
    last = dict.fromkeys(ROLES)
    seq = iter(rows)
    for (key,level,angle,j),place in run.offers(g):
        refs = {}
        with run.view(g,*place):
            angles,current = vision.observe(key,angle,level)
            visual = median(angles) if angles else None
            for k in ROLES:
                r = next(seq)
                assert r['role']==k and r['seed']==key['seed']
                hits = []
                if visual is not None:
                    for image,a,b in offsets[k]:
                        m = vision.register(image,current)
                        if m:
                            hits.append((visual+a-m['rotation'],visual+b-m['rotation']))
                pred,match = vision.recall(arcs[k],current,angles)
                gravity = pred['bank']
                corrected = mean(x for x,y in hits) if hits else None
                available = [v for v in (gravity,corrected) if v is not None]
                pooled = last[k]
                if visual is not None and offsets[k]:
                    pooled = visual+mean(a for image,a,b in offsets[k])
                expected = dict(zero=0.,pooled=pooled,gravity=gravity,
                                combined=mean(available) if available else None,
                                first=hits[0][0] if hits else None,raw=mean(y for x,y in hits) if hits else None)[k]
                assert r['cue']==dict(estimate=expected,matched=len(hits),gravity=match,visual=visual,
                                      offsets=len(offsets[k]),arcs=len(arcs[k]))
                assert r['estimate']==expected
                tag = pilot.target(expected)
                ref = refs.setdefault(tag,r)
                assert r['source']==ref['role']
                assert all(r[q]==ref[q] for q in ('trace','prefix','detections','contacts'))
                origin = r['prefix']['origin']
                assert origin[1:4]==[tag*360/4096]*3 and origin==r['prefix']['prep'][-1]['issued']
                virtual = dict(r,estimate=None,prefix=dict(origin=[0.]*5,prep=[dict(issued=[0.]*5)]))
                lesson = check.check_lesson(virtual,slope)
                assert lesson['drift']==r['drift']
                if lesson['adjusted'] is not None:
                    last[k] = lesson['adjusted']-sum(origin)
                    if visual is not None:
                        offsets[k].append((current,last[k]-visual,lesson['original']-sum(origin)-visual))
                moments = vision.ready.prior.update(r['trace'],[0.,0.])
                if moments[1]>1e-8:
                    arcs[k].append(dict(key=current,moments=moments))
                if level is None:
                    assert lesson['drift'] is None and moments[1]<=1e-8
                yield (key,level,angle,j,expected),r
    assert next(seq,None) is None


def verify(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    rows = sim.play.read(run.path(g))
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    priors = json.loads(trial.prior.STATE.read_text())
    mech = 'alternate' if job.run.alternate(g) else 'original'
    records = []
    with (patch.multiple(job,STATE=trial.prior.STATE,bind=lambda engine,g,k:run.policy(engine,g)),
          patch.object(score.timing.face_response,'packets',lambda r:score.timing.packets(r,cost)),
          job.run.study.control.ceiling.original(job.SCRIPT) as engine,
          subprocess.Popen(['node',str(score.audit.PLANT),mech],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                           text=True) as actuator):
        for case,r in history(g,rows):
            k = r['role']
            score.timing.timing(r,cost)
            metric,hold = score.evaluate(r,case,k,engine,actuator,g)
            metric.update(prediction=score.posterior(r,k,priors,True),source=r['source'],drift=r['drift'],
                          window=prior.window(r),partial=r['drift'] is not None and pilot.arc.original(r) is None,
                          cue=r['cue'])
            records.append((k,metric,hold))
    assert actuator.returncode==0
    return records,process_time()-start


def grade(groups,waits,holds):
    def subset(indices,level=None):
        rows = {k:[r for r in arr if r['offer'] in indices and (level is None or r['level']==level)]
                for k,arr in groups.items()}
        scores = {k:dict(score.audit.full.summary(arr),abs_tilt=mean(abs(r['realized']) for r in arr),
                         missing=sum(r['drift'] is None for r in arr),preparation=mean(r['prep_path'] for r in arr))
                  for k,arr in rows.items()}
        common = score.audit.full.strongest([r for v in rows.values() for r in v])
        changes = {k:score.audit.full.compare(rows['combined'],rows[k],common) for k in ROLES[1:]}
        motion = {k:score.audit.prior.audit.panel_score.summary([dict(r,**r['movement']) for r in v])
                  for k,v in rows.items()}
        return dict(scores=scores,changes=changes,motion=motion,matched=prior.matched(rows))
    familiar = [1,2,3,5,6,7]
    parts = {k:subset(v) for k,v in dict(novel=[0,4],later=familiar,grip=[1],camera=[2,7],both=[3,5],
                                          returning=[6],all=range(8)).items()}
    parts.update(weak=subset(familiar,.74),strong=subset(familiar,.83))
    diffs = parts['later']['changes']
    new = [a['seed'] for a,b in zip(groups['combined'],groups['zero'],strict=True)
           if a['gate'] is None and b['gate'] is not None]
    motion = parts['all']['motion']
    checks = dict(reset=diffs['zero']['pair']['net']>=4 and diffs['zero']['triple']['net']>=2,
                  pooled=diffs['pooled']['pair']['net']>=2,
                  trim=all(diffs[k]['active']['drop_best']>0 for k in ('pooled','zero')),
                  histories=diffs['zero']['pair']['drop_best_group']>0,
                  novel=all(not r['cue']['matched'] and r['cue']['gravity'] is None
                            for v in groups.values() for r in v if r['offer'] in (0,4)),
                  release=not new and not motion['combined']['early'] and
                          not any(v['allowed'] or v['wrote'] for v in waits['combined']),
                  motion=score.audit.prior.audit.audit.movement(motion['combined'],motion['zero']))
    credit = {k:diffs[k]['pair']['net']>0 and diffs[k]['active']['drop_best']>0
              for k in ('first','raw','gravity')}
    return dict(parts=parts,checks=checks,new_misses=new,advance=all(checks.values()),
                credit=credit,settle=score.audit.comparison.paired_holds(holds,groups))


def main():
    start = process_time()
    groups,waits,holds,cpu = score.base.collect(ROLES,verify,job.room.ROOMS)
    assert all(len(v)==32 for v in groups.values()) and all(len(v)==4 for v in waits.values())
    result = grade(groups,waits,holds)
    files = {Path(__file__),ROOT/'PROTOCOL.md',PRIOR,job.pair.host.CAL,trial.prior.STATE,
             *[run.path(g) for g in range(4)],*[Path(m.__file__) for m in
             (run,prior,check,run.throw,pilot.arc,vision,vision.study,run.scene,pilot,score,job,job.room)]}
    result.update(groups=groups,holds=holds,waits=waits,cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['checks'],result['new_misses'],result['credit'],result['cpu'])
    for name,p in result['parts'].items():
        print(name,[(k,v['pair'],v['triple'],v['all_active'],v['misses'],round(v['abs_tilt'],2))
                    for k,v in p['scores'].items()])


if __name__=='__main__':
    main()
