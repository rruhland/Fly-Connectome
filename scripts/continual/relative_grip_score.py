"""CL970. Validate history-conditioned posture, simulated play and retained controls."""
import json
from pathlib import Path
from statistics import mean
import subprocess
from time import process_time
from unittest.mock import patch

from . import relative_grip as run, fresh_grips_score as prior, throw_probe_score as check
from .relative_grip import ROOT,ROLES,PRIOR,job,sim,arc,trial,panel
from .body_recheck import score

ALL = (*ROLES,'original','reset')


def history(g,rows,redraw=False):
    """Reconstruct every public update and check reused preparations independently."""
    slope = json.loads(PRIOR.read_text())['slope']
    offsets = {k:[] for k in ROLES}
    last = dict.fromkeys(ROLES)
    earlier = sim.play.read(panel.ROOT/f'part-{g}.json.gz')
    refs = {(r['seed'],'968/'+r['role']):r for r in earlier}
    cases = []
    seq = iter(rows)
    for key,level,angle,j in run.offers(g):
        if redraw:
            image = run.view(key,angle,level)
        for k in ROLES:
            r = next(seq)
            if not redraw and k=='broad':
                image = r['image']
            assert r['image']==image and r['role']==k and r['seed']==key['seed']
            tag = key['seed'],r['source']
            if r['source']==k:
                refs[tag] = r
            ref = refs[tag]
            assert all(ref[q]==r[q] for q in ('trace','detections','contacts','prefix'))
            bias = offsets[k]
            expected = image+mean(bias) if image is not None and bias else last[k]
            assert expected==r['estimate']
            cases.append((key,level,angle,j,expected))
            assert r['prefix']['origin'][1:4]==[panel.target(expected)*360/4096]*3
            l = r['lesson']
            # A comparison against zero pitch checks the lesson before the
            # actual observed preparation is subtracted from it.
            virtual = dict(r,estimate=None,prefix=dict(origin=[0.]*5,prep=[dict(issued=[0.]*5)]))
            check.check_lesson(virtual,slope)
            assert r['drift']==l['drift']
            if level is None:
                assert l['drift'] is None
            if l['drift'] is not None and not (k=='once' and bias):
                angle_update = l['original' if k=='raw' else 'adjusted']
                last[k] = angle_update-sum(r['prefix']['prep'][-1]['issued'])
                if k!='recent' and image is not None:
                    bias.append(last[k]-image)
            assert r['after']==last[k] and r['offsets']==bias
    assert next(seq,None) is None
    return cases


def verify(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    rows = sim.play.read(run.path(g))
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    priors = json.loads(trial.prior.STATE.read_text())
    mech = 'alternate' if job.run.alternate(g) else 'original'
    records = []
    with (job.room.view(g),patch.multiple(job,STATE=trial.prior.STATE,bind=lambda engine,g,k:run.policy(engine,g)),
          patch.object(score.timing.face_response,'packets',lambda r:score.timing.packets(r,cost)),
          job.run.study.control.ceiling.original(job.SCRIPT) as engine,
          subprocess.Popen(['node',str(score.audit.PLANT),mech],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                           text=True) as actuator):
        for case,r in zip(history(g,rows,True),rows,strict=True):
            k = r['role']
            score.timing.timing(r,cost)
            metric,hold = score.evaluate(r,case,k,engine,actuator,g)
            metric.update(prediction=score.posterior(r,k,priors,True),source=r['source'],drift=r['drift'],
                          window=prior.window(r),partial=r['drift'] is not None and arc.original(r) is None)
            records.append((k,metric,hold))
    assert actuator.returncode==0
    return records,process_time()-start


def grade(groups,waits,holds):
    def subset(indices):
        rows = {k:[r for r in arr if r['offer'] in indices] for k,arr in groups.items()}
        scores = {k:dict(score.audit.full.summary(arr),abs_tilt=mean(abs(r['realized']) for r in arr),
                         missing=sum(r['drift'] is None for r in arr),preparation=mean(r['prep_path'] for r in arr))
                  for k,arr in rows.items()}
        common = score.audit.full.strongest([r for v in rows.values() for r in v])
        changes = {k:score.audit.full.compare(rows['broad'],rows[k],common) for k in ALL[1:]}
        motion = {k:score.audit.prior.audit.panel_score.summary([dict(r,**r['movement']) for r in v])
                  for k,v in rows.items()}
        return dict(scores=scores,changes=changes,motion=motion,matched=prior.matched(rows))
    parts = {k:subset(v) for k,v in dict(prior.STAGES,switches=[3,5]).items()}
    switches,full = parts['switches'],parts['all']
    def moved(k):
        e = switches['changes'][k]
        return e['pair']['net']>=3 and e['triple']['net']>=2 and e['active']['drop_best']>0
    def credit(k):
        e = full['changes'][k]
        return e['pair']['net']>0 and e['active']['drop_best']>0
    new = [a['seed'] for a,b in zip(groups['broad'],groups['reset'],strict=True)
           if a['gate'] is None and b['gate'] is not None]
    motion = full['motion']
    checks = dict(angle=switches['scores']['broad']['abs_tilt']<=1,
                  recent=moved('recent'), original=moved('original'),
                  repeats=parts['repeat']['changes']['original']['pair']['net']>=0,
                  release=not new and not motion['broad']['early'] and
                          not any(v['allowed'] or v['wrote'] for v in waits['broad']),
                  motion=score.audit.prior.audit.audit.movement(motion['broad'],motion['reset']))
    return dict(parts=parts,checks=checks,new_misses=new,advance=all(checks.values()),
                credit=dict(updates=credit('once'),correction=credit('raw')),
                settle=score.audit.comparison.paired_holds(holds,groups))


def main():
    start = process_time()
    archive = panel.ROOT/'results.json'
    old = json.loads(archive.read_text())
    assert all(score.base.digest(k)==v for k,v in old['pins'].items())
    groups,waits,holds,cpu = score.base.collect(ROLES,verify,job.room.ROOMS)
    for label,source in [('original','broad'),('reset','reset')]:
        for dst,field in [(groups,'groups'),(waits,'waits')]:
            dst[label] = [dict(r,role=label) for r in old[field][source]]
        holds.extend(dict(v,role=label) for v in old['holds'] if v['role']==source)
    assert all(len(v)==24 for v in groups.values()) and all(len(v)==4 for v in waits.values())
    result = grade(groups,waits,holds)
    files = {archive,Path(__file__),ROOT/'PROTOCOL.md',PRIOR,*[run.path(g) for g in range(4)],
             *[Path(m.__file__) for m in (run,prior,check,run.throw,arc.study.learned_ready)]}
    result.update(groups=groups,holds=holds,waits=waits,cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['checks'],result['new_misses'],result['credit'],result['cpu'])
    for name,p in result['parts'].items():
        print(name,[(k,v['pair'],v['triple'],v['all_active'],v['misses'],round(v['abs_tilt'],2))
                    for k,v in p['scores'].items()])


if __name__=='__main__':
    main()
