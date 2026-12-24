"""CL986. Independently check feasible discrete increments and simulated responses."""
from math import floor
from pathlib import Path
import json
import subprocess
from time import process_time
from unittest.mock import patch

from . import joint_balance as run,roll_gap_score as audit
from .joint_balance import ROOT,ROLES,SCRIPT,gap
from .roll_gap_score import sim,trial,source,job,score,movement,load,STEP,full

OLD = gap.ROOT/'results.json'
REFERENCES = ('retain','recall','fixed')


def verify_balance(row):
    origin = [q/STEP for q in row['prefix']['origin'][1:4]]
    before = previous = origin
    changes = count = 0
    for t in row['trace']:
        actual = [v/STEP for v in t['issued'][1:4]]
        note = t['balance']
        assert bool(note)==(t['started'] and not t['stopped'])
        if note:
            count += 1
            read = t['readout']
            raw = note['raw']
            if read or t['opening'] or t['effect']['n']:
                for j,(p,o) in enumerate(zip(previous,origin)):
                    z = p+read['change'][j]/STEP if read else o+.75*(p-o)
                    assert raw[j]==max(-34,p-8,o-34,min(34,p+8,o+34,floor(z+.5)))
            options = []
            for n in (0,-1,1):
                u = [x+n*d for x,d in zip(raw,(3,-2,-1))]
                if all(abs(x)<=34 and abs(x-p)<=8 and abs(x-o)<=34 for x,p,o in zip(u,previous,origin)):
                    cost = sum((x-p)**2+(x-2*p+b)**2 for x,p,b in zip(u,previous,before))
                    options.append((cost,abs(n),n,u))
            _,_,choice,best = min(options)
            assert actual==best and note['n']==choice and sum(raw)==sum(actual)
            changes += int(choice!=0)
        before,previous = previous,actual
    return dict(count=count,changes=changes)


def verify(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    rows = iter(sim.play.read(run.path(g)))
    refs = {(r['seed'],r['role']):r for path in [gap.path(g),source.path(g)] for r in sim.play.read(path)}
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    state = json.loads(trial.prior.STATE.read_text())
    mech = 'alternate' if job.run.alternate(g) else 'original'
    forward = score.audit.prior.verify

    def short(*args):
        with patch.object(sim.motor.long_offer,'LAST',59):
            return forward(*args)

    records = []
    with (patch.multiple(job,STATE=trial.prior.STATE,bind=gap.policy),
          patch.object(score.audit.prior,'verify',short),
          patch.object(score.timing.face_response,'packets',lambda r:score.timing.packets(r,cost)),
          job.run.study.control.ceiling.original(SCRIPT) as engine,
          subprocess.Popen(['node',str(score.audit.PLANT),mech],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                           text=True) as actuator):
        for (key,level,angle,j),place,wrist in gap.offers(g):
            ref = refs[key['seed'],'retain']
            row = next(rows)
            first = score.audit.comparison.match(row,ref)
            with gap.learn.view(g,key,place,wrist):
                case = key,level,angle,j,refs[key['seed'],'recall']['estimate']
                score.timing.timing(row,cost)
                metric,hold = score.evaluate(row,case,'balanced',engine,actuator,g)
                metric.update(prediction=score.posterior(row,'broad',state,True),first=first,
                              roll=audit.verify_roll(dict(row,role='retain')),balance=verify_balance(row))
                if level is not None:
                    metric['comparisons'] = {u:movement.compare_motion(row,refs[key['seed'],u]) for u in REFERENCES}
                records.append(('balanced',metric,hold))
    assert actuator.returncode==0 and next(rows,None) is None
    return records,process_time()-start


def grade(groups,waits,holds):
    scores = {name:{k:full.summary([r for r in v if level is None or r['level']==level])
                    for k,v in groups.items()} for name,level in [('all',None),('weak',.74),('strong',.83)]}
    changes = {u:movement.comparison(groups,'balanced',u) for u in REFERENCES}
    m = changes['retain']['motion']['matched']
    a,b = m['learner'],m['base']
    delta = changes['retain']['change']
    rows = groups['balanced']
    checks = dict(fast=a['fast']<=.9*b['fast'],turns=a['turns']<=b['turns'],jerk=a['jerk']<=1.1*b['jerk'],
                  play=all(delta[x]['net']>=0 for x in ('pair','triple','active')),
                  release=all(r['gate']==s['gate'] and (r['write'] is None or r['write']>=0)
                              for r,s in zip(rows,groups['retain'],strict=True))
                  and not any(r['wrote'] or r['allowed'] for r in waits['balanced']))
    return dict(scores=scores,changes=changes,checks=checks,passed=all(checks.values()),
                commands={k:sum(r['balance'][k] for r in rows) for k in ('count','changes')},
                settle=score.audit.comparison.paired_holds(holds,('balanced','retain')))


def main():
    start = process_time()
    files = set()
    old = load(OLD,files)
    groups,waits,holds,cpu = score.base.collect(ROLES,verify,job.room.ROOMS)
    assert len(groups['balanced'])==24 and len(waits['balanced'])==4
    groups.update({k:old['groups'][k] for k in REFERENCES})
    holds.extend(r for r in old['holds'] if r['role']=='retain')
    result = grade(groups,waits,holds)
    files.update({Path(__file__),ROOT/'PROTOCOL.md',Path(f'scripts/continual/{SCRIPT}.cjs'),
                  Path('scripts/continual/face_response.cjs'),*[run.path(g) for g in range(4)],
                  *[Path(m.__file__) for m in (run,audit,gap,movement,score)]})
    result.update(groups=groups,waits=waits,holds=holds,cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['checks'],result['commands'],result['cpu'])
    for name,p in result['scores'].items():
        print(name,[(k,r['pair'],r['triple'],r['all_active'],r['target_hits']) for k,r in p.items()])


if __name__=='__main__':
    main()
