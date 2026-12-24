"""CL985. Rebuild the learned roll response and verify every issued reference."""
import json
from math import floor
from pathlib import Path
import subprocess
from time import process_time
from unittest.mock import patch

from . import roll_gap as run, roll_feedback_score as response, undo_play_score as movement
from .roll_gap import ROOT,ROLES,SCRIPT,job,trial,sim,source
from .failure_transfer_score import full,score
from .flight_lessons_score import load

STEP = 360/4096
ALL = (*ROLES,'recall','fixed')
OLD = source.ROOT/'results.json'


def verify_roll(row):
    response.check_weights(dict(row,role='online'))
    previous = gaps = away = 0
    for t in row['trace']:
        note = t['roll']
        if note:
            if note['pred']:
                u = previous+note['pred']['change']/STEP
            else:
                gaps += 1
                away += int(previous!=0)
                u = previous if row['role']=='retain' else previous*.75
            expected = max(-34,previous-8,min(34,previous+8,floor(u+.5)))
            assert t['issued'][4]==STEP*expected
        previous = t['issued'][4]/STEP
    return dict(gaps=gaps,away=away)


def verify(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    rows = iter(sim.play.read(run.path(g)))
    refs = {(r['seed'],r['role']):r for r in sim.play.read(source.path(g))}
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    priors = json.loads(trial.prior.STATE.read_text())
    mech = 'alternate' if job.run.alternate(g) else 'original'
    forward = score.audit.prior.verify

    def short(*args):
        with patch.object(sim.motor.long_offer,'LAST',59):
            return forward(*args)

    records = []
    with (patch.multiple(job,STATE=trial.prior.STATE,bind=run.policy),
          patch.object(score.audit.prior,'verify',short),
          patch.object(score.timing.face_response,'packets',lambda r:score.timing.packets(r,cost)),
          job.run.study.control.ceiling.original(SCRIPT) as engine,
          subprocess.Popen(['node',str(score.audit.PLANT),mech],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                           text=True) as actuator):
        for (key,level,angle,j),place,wrist in run.offers(g):
            batch = {k:next(rows) for k in ROLES}
            batch.update({k:refs[key['seed'],k] for k in source.ROLES})
            ref = batch['recall']
            first_gap = score.audit.comparison.match(batch['retain'],batch['online'])
            if first_gap is not None:
                t = next(t for t in batch['retain']['trace'] if t['i']==first_gap)
                assert t['roll']['pred'] is None
            with run.learn.view(g,key,place,wrist):
                for k in ROLES:
                    row = batch[k]
                    first = score.audit.comparison.match(row,ref)
                    case = key,level,angle,j,ref['estimate']
                    score.timing.timing(row,cost)
                    metric,hold = score.evaluate(row,case,k,engine,actuator,g)
                    metric.update(prediction=score.posterior(row,'broad',priors,True),first=first,
                                  gap=first_gap,roll=verify_roll(row))
                    if level is not None:
                        metric['comparisons'] = {u:movement.compare_motion(row,batch[u]) for u in ALL if u!=k}
                    records.append((k,metric,hold))
    assert actuator.returncode==0 and next(rows,None) is None
    return records,process_time()-start


def grade(groups,waits,holds):
    scores = {name:{k:full.summary([r for r in v if level is None or r['level']==level])
                    for k,v in groups.items()} for name,level in [('all',None),('weak',.74),('strong',.83)]}
    changes = {k:{u:movement.comparison(groups,k,u) for u in ALL if u!=k} for k in ROLES}
    checks = {}
    for k in ROLES:
        def matched(u):
            m = changes[k][u]['motion']['matched']
            return m['learner'],m['base']
        a,b = matched('recall')
        c,d = matched('fixed')
        delta = changes[k]['recall']['change']
        checks[k] = dict(fast=a['fast']<=.85*b['fast'],turns=a['turns']<b['turns'],jerk=a['jerk']<=1.1*b['jerk'],
                         fixed=c['turns']<=1.1*d['turns'] and c['jerk']<=1.1*d['jerk'],
                         play=all(delta[x]['net']>=0 for x in ('pair','triple','active')),
                         release=all(r['gate']==s['gate'] and (r['write'] is None or r['write']>=0)
                                     for r,s in zip(groups[k],groups['recall'],strict=True))
                         and not any(r['wrote'] or r['allowed'] for r in waits[k]))
    gap = changes['retain']['online']
    m = gap['motion']['matched']
    credit = m['learner']['fast']<m['base']['fast'] and all(gap['change'][x]['net']>=0 for x in ('pair','active'))
    return dict(scores=scores,changes=changes,checks=checks,credit=credit,
                settle=score.audit.comparison.paired_holds(holds,{k:groups[k] for k in ROLES}))


def main():
    start = process_time()
    files = set()
    old = load(OLD,files)
    groups,waits,holds,cpu = score.base.collect(ROLES,verify,job.room.ROOMS)
    assert all(len(v)==24 for v in groups.values()) and all(len(v)==4 for v in waits.values())
    groups.update({k:v[1::2] for k,v in old['groups'].items()})
    result = grade(groups,waits,holds)
    files.update({Path(__file__),ROOT/'PROTOCOL.md',job.pair.host.CAL,trial.prior.STATE,score.audit.PLANT,
                  *[Path(f'scripts/continual/{s}.cjs') for s in (SCRIPT,'roll_feedback','body_diversity','motion_credit')],
                  *[run.path(g) for g in range(4)],*[Path(m.__file__) for m in
                  (run,source,response,movement,movement.paired,run.learn,trial,score,job,job.room,full)]})
    result.update(groups=groups,waits=waits,holds=holds,cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['checks'],result['credit'],result['cpu'])
    for name,p in result['scores'].items():
        print(name,[(k,r['pair'],r['triple'],r['all_active'],r['target_hits']) for k,r in p.items()])


if __name__=='__main__':
    main()
