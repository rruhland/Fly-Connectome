"""CL964. Rebuild learning history and replay commands, observations and stopping."""
from pathlib import Path
import json
from statistics import mean
import subprocess
from time import process_time
from unittest.mock import patch

from . import drift_ready as study
from .drift_ready import ROOT, ROLES, PRIOR, job, sim, trial
from .body_recheck import score


def validate(v, initial, k, slope):
    marks = study.drift.eye.sim_marks(v['detections'])
    label = None
    for i in range(1,len(marks)+1):
        label = study.drift.eye.landmarks(marks[:i])
        if label:
            break
    drift = label and label['drift_r']*1000/label['interval_ms']
    assert v['drift']==drift and v['estimate']==initial
    new = initial
    if drift is not None and (k=='broad' or (k=='locked' and initial is None)):
        new = drift/slope-sum(v['prefix']['prep'][-1]['issued'])
    assert v['after']==new
    return new


def verify(g):
    start = process_time()
    rows = iter(sim.play.read(study.path(g)))
    slope = json.loads(PRIOR.read_text())['slope']
    state = dict.fromkeys(ROLES)
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    priors = json.loads(trial.prior.STATE.read_text())
    mech = 'alternate' if job.run.alternate(g) else 'original'
    data = []
    with (job.room.view(g), patch.object(job,'STATE',trial.prior.STATE),
          patch.object(score.timing.face_response,'packets',lambda r: score.timing.packets(r,cost)),
          job.run.study.control.ceiling.original(job.SCRIPT) as engine,
          subprocess.Popen(['node',str(score.audit.PLANT),mech], stdin=subprocess.PIPE,
                           stdout=subprocess.PIPE,text=True) as actuator):
        for key,level,angle,j in study.offers(g):
            seen = {}
            for k in ROLES:
                r = next(rows)
                score.timing.timing(r,cost)
                case = (key,level,angle,j,state[k])
                with patch.object(job,'bind',lambda engine,g,k: study.policy(engine,g)):
                    metric,hold = score.evaluate(r,case,k,engine,actuator,g)
                metric['prediction'] = score.posterior(r,k,priors,True)
                metric['drift'] = r['drift']
                if state[k] in seen:
                    ref = seen[state[k]]
                    assert r['trace']==ref['trace'] and r['contacts']==ref['contacts']
                seen[state[k]] = r
                state[k] = validate(r,state[k],k,slope)
                if level is None:
                    assert r['drift'] is None
                data.append((k,metric,hold))
    assert next(rows,None) is None and actuator.returncode==0
    return data,process_time()-start


def grade(groups,waits,holds):
    def subset(indices):
        rows = {k:[r for r in v if r['offer'] in indices] for k,v in groups.items()}
        scores = {k:dict(score.audit.full.summary(v), abs_tilt=mean(abs(r['realized']) for r in v),
                         missing=sum(r['drift'] is None for r in v)) for k,v in rows.items()}
        common = score.audit.full.strongest([r for v in rows.values() for r in v])
        changes = {k:score.audit.full.compare(rows['broad'],rows[k],common) for k in ROLES[1:]}
        motion = {k:score.audit.prior.audit.panel_score.summary([dict(r,**r['movement']) for r in v])
                  for k,v in rows.items()}
        return dict(scores=scores,changes=changes,motion=motion)
    parts = {key:subset(ids) for key,ids in dict(initial=[0], first=[1,2], switch=[4], second=[5,6],
                                                  repeat=[1,2,5,6], full=[0,1,2,4,5,6]).items()}
    a = parts['repeat']
    e = a['changes']['reset']
    m = a['motion']
    new = [v['seed'] for v,b in zip(groups['broad'],groups['reset'],strict=True)
           if v['gate'] is None and b['gate'] is not None]
    checks = dict(pairs=e['pair']['net']>=4 and e['pair']['drop_best_group']>0,
                  fourth=e['triple']['net']>=2,total=e['active']['drop_best']>0,
                  relearn=parts['second']['changes']['locked']['pair']['net']>0,
                  release=not new and not parts['full']['motion']['broad']['early'] and
                          not any(r['wrote'] or r['allowed'] for r in waits['broad']),
                  motion=score.audit.prior.audit.audit.movement(m['broad'],m['reset']))
    return dict(parts=parts,new_misses=new,settle=score.audit.comparison.paired_holds(holds,groups),
                checks=checks, advance=all(checks.values()))


def main():
    start = process_time()
    assert study.train()==json.loads(PRIOR.read_text())
    groups, waits, holds, cpu = score.base.collect(ROLES,verify,job.room.ROOMS)
    assert all(len(v)==24 for v in groups.values()) and all(len(v)==4 for v in waits.values())
    result = grade(groups,waits,holds)
    files = {Path(__file__),PRIOR,ROOT/'PROTOCOL.md',trial.prior.STATE,score.audit.PLANT,job.pair.host.CAL,
             Path(f'scripts/continual/{job.SCRIPT}.cjs'),
             *[Path(s.__file__) for s in (study,trial,job,job.room,score,study.drift,study.drift.eye)],
             *[study.path(g) for g in range(4)],
             *[s.ROOT/f'{k}-{g}.json.gz' for s in (study.learned_ready,study.ready_replication)
               for g in range(4) for k in ('online','reset')]}
    pins = {str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files}
    result.update(groups=groups,waits=waits,holds=holds,pins=pins,cpu=cpu+process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['checks'],result['new_misses'],result['cpu'])
    for name,p in result['parts'].items():
        print(name,[(k,v['pair'],v['triple'],v['all_active'],v['missing'],round(v['abs_tilt'],2))
                    for k,v in p['scores'].items()])


if __name__=='__main__':
    main()
