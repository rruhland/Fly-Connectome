"""CL993. Compare updated and frozen wrist response, with two independent laws."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import mean
import subprocess
from time import process_time
from unittest.mock import patch

import numpy as np

from . import roll_settling as run, roll_gap_score as prior
from .roll_settling import ROOT,ROLES,SCRIPT,LAWS,job,trial,sim,source
from .roll_gap_score import response,score,movement,full,load

PLANTS = dict(original=score.audit.PLANT,ringing=Path('scripts/continual/ringing_plant.cjs'))


def replay_step(law):
    commands = [[0,0,0,0,1]]*20
    output = subprocess.check_output(['node',str(PLANTS[law])],input=json.dumps(commands)+'\n',text=True)
    y = [q[4] for q in json.loads(output)['quiet']]
    # Independent second-order position recurrence and original lag.
    x = older = 0.
    for i,q in enumerate(y[1:]):
        x,older = (1.17*x-.55*older+.38 if law=='ringing' else 1.),x
        assert abs(q-(.35*y[i]+.65*x))<1e-12
    return y


def verify(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    rows = iter(sim.play.read(run.path(g)))
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    mech = 'alternate' if job.run.alternate(g) else 'original'
    records = []
    forward = score.audit.prior.verify

    def longer(row,*args):
        with patch.object(sim.motor.long_offer,'LAST',179 if row['level'] else 59):
            return forward(row,*args)

    with (source.guard(),patch.object(job,'STATE',trial.prior.STATE),
          patch.object(score.audit.prior,'verify',longer),
          patch.object(score.timing.face_response,'packets',lambda r:score.timing.packets(r,cost)),
          job.run.study.control.ceiling.original(SCRIPT) as engine,ExitStack() as stack):
        plants = {law:stack.enter_context(subprocess.Popen(['node',str(script),mech],stdin=subprocess.PIPE,
                  stdout=subprocess.PIPE,text=True)) for law,script in PLANTS.items()}
        for case,place,wrist,offset,ref in run.offers(g):
            key,level,angle,j = case
            with run.view(g,key,place,wrist,offset):
                for law in LAWS:
                    batch = {k:next(rows) for k in ROLES}
                    a,b = batch.values()
                    if law=='original':
                        assert a['trace'][:len(ref['trace'])]==ref['trace']
                        assert a['detections'][:len(ref['detections'])]==ref['detections']
                    first = score.audit.comparison.match(a,b)
                    if first is not None:
                        x,y = (next(t for t in r['trace'] if t['i']==first) for r in (a,b))
                        assert x['issued'][:4]==y['issued'][:4] and x['roll']['w']!=y['roll']['w']
                    for k,r in batch.items():
                        assert r['law']==law and r['prefix']==ref['prefix']
                        score.timing.timing(r,cost)
                        response.check_weights(r)
                        with patch.object(job,'bind',lambda e,g,k:run.policy(e,g,k,law)):
                            m,h = score.evaluate(r,(*case,ref['estimate']),k,engine,plants[law],g)
                        m.update(first=first,alignment=response.alignment(r))
                        if level and k=='online':
                            m['comparisons'] = dict(fixed=movement.compare_motion(a,b))
                        records.append((law,k,m,h))
    assert next(rows,None) is None and all(p.returncode==0 for p in plants.values())
    return records,process_time()-start


def grade(groups,waits,holds):
    summary = {name:{k:full.summary([r for r in v if level is None or r['level']==level])
                     for k,v in groups.items()} for name,level in [('all',None),('weak',.74),('strong',.83)]}
    alignment = {k:{(r['seed'],a['n']):a['error'] for r in v for a in r['alignment']} for k,v in groups.items()}
    common = sorted(set.intersection(*(set(v) for v in alignment.values())))
    error = {k:mean(v[i] for i in common) for k,v in alignment.items()}
    diff = movement.comparison(groups,'online','fixed')
    change = diff['change']
    move = diff['motion']['matched']
    checks = dict(pairs=change['pair']['net']>=0,fourth=change['triple']['net']>=0,
                  hits=change['active']['drop_best']>0,eight=change['eight']['net']>=0,
                  permission=all(a['gate']==b['gate'] for a,b in zip(*groups.values(),strict=True))
                  and not any(r['write'] is not None and r['write']<0 for v in groups.values() for r in v)
                  and not any(r['allowed'] or r['wrote'] for v in waits.values() for r in v),
                  motion=all(move['learner'][k]<=1.1*move['base'][k] for k in ('turns','jerk')))
    return dict(summary=summary,common=len(common),error=error,contrast=diff,checks=checks,
                settle=score.audit.comparison.paired_holds(holds,groups))


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',job.pair.host.CAL,trial.prior.STATE,*PLANTS.values(),
             *[Path(f'scripts/continual/{s}.cjs') for s in (SCRIPT,'roll_feedback','body_diversity',
                'motion_credit','delayed_contacts','recorded_motion')],
             *[run.path(g) for g in range(4)],*[Path(m.__file__) for m in
                (run,prior,source,response,movement,movement.paired,trial,score,job,full)]}
    load(source.ROOT/'results.json',files)
    result = {law:dict(groups={k:[] for k in ROLES},waits={k:[] for k in ROLES},holds=[],
                       step=replay_step(law)) for law in LAWS}
    cpu = 0.
    with ProcessPoolExecutor(4) as pool:
        for data,elapsed in pool.map(verify,range(4)):
            cpu += elapsed
            for law,k,m,h in data:
                d = result[law]
                if h is None:
                    d['waits'][k].append(m)
                else:
                    d['groups'][k].append(m)
                    d['holds'].append(h)
    for law,d in result.items():
        assert all(len(v)==16 for v in d['groups'].values()) and all(len(v)==8 for v in d['waits'].values())
        d.update(grade(d['groups'],d['waits'],d['holds']))
        print(law,d['checks'],d['common'],d['error'],d['summary']['all'])
    result.update(cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()
