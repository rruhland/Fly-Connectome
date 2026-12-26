"""CL1336. Check arm cycle, public body inputs, current camera and feedback."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np
from . import changing_arm as run, lift_choice_score as prior, arm_cycle_score as cycle
from .changing_arm import ROOT,MODES
from .lift_choice_score import report,sim,base,fit,panel


def check(rows,g,policy):
    # CL1335 uses its fixed opening ratio in both conditions. Apply the
    # independent arithmetic check to copies, changing only the weights
    # that supply the response vector, after dense feedback verification.
    first = None
    for row in rows:
        tape = []
        for t in row['trace']:
            if t['choice'] and first is None:
                first = t['readout']['weights']
            if t['readout'] and first and run.MODE=='initial':
                t = dict(t,readout=dict(t['readout'],weights=first))
            tape.append(t)
        with patch.object(prior.run,'MODE','fixed'):
            prior.check([dict(row,trace=tape)],g,policy)


def audit(name):
    with (patch.multiple(panel,run=run,ROOT=ROOT,check=check,fit=fit),
          patch.multiple(panel.ref.parent,ACTUATOR=cycle.ACTUATOR,mechanical=cycle.check_body)):
        panel.audit(name)


def response(row):
    note = next((t['choice'] for t in row['trace'] if t.get('choice')),None)
    if not note:
        return None
    curves = np.array(json.loads(cycle.GAINS.read_text())['gain'])
    # Compare to an isolated unit write, excluding the settling perturbation.
    g = (row['seed']-run.FIRST)//9
    alt = bool(run.play.job.run.alternate(g)) ^ (3<=row['offer']<6)
    expected = cycle.curve(np.ones((4,3)),alt,curves)[3]
    observed = note['body']
    return dict(seed=row['seed'],expected=expected.tolist(),observed=observed,
                error=float(np.mean(abs(expected-observed))))


def main():
    sources = [fit.ROOT/'results.json',ROOT/'PROTOCOL.md',cycle.ACTUATOR,cycle.GAINS,
               Path(cycle.__file__),Path(panel.__file__),Path(prior.__file__),Path(__file__)]
    files = {*sources,*map(Path,json.loads(sources[0].read_text())['pins'])}
    earlier = report.earlier
    traces,groups,waits,d,holds,cpu = {},{},{},{},[],0.
    for name in MODES:
        path = ROOT/name/'audit.json'
        if not path.exists():
            audit(name)
        a = json.loads(path.read_text())
        files.add(path)
        for p,digest in a['pins'].items():
            assert sha256(Path(p).read_bytes()).hexdigest()==digest
            files.add(Path(p))
        cpu += a['cpu']
        groups[name] = [dict(r,role=name) for r in a['records']]
        waits[name] = a['waits']
        holds.extend(dict(r,role=name) for r in a['holds'])
        with patch.object(run,'MODE',name):
            traces.update({(name,r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))})
    start = process_time()
    with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
        d['statistics'] = earlier.study.panel.summarize(groups,waits,traces)
    for name,s in d['statistics'].items():
        rows = groups[name]
        s['rooms'] = [base.count([r for r in rows if r['group']==g]) for g in range(4)]
        s['phases'] = {k:base.count([r for r in rows if r['offer'] in when]) for k,when in
                       dict(first=[0],second=[1],turn=[2,5],early=[0,1,2],changed=[3,4,5],restored=[6,7]).items()}
        s['second'] = [r['seed'] for r in rows if r['active'][1:2]==[True]]
        s['pairs'] = [r['seed'] for r in rows if r['active'][1:3]==[True,True]]
        s['response'] = [response(traces[name,r['seed']]) for r in rows]
        print(name,s['all'],s['sustained'],s['pairs'],flush=True)
    for g in range(4):
        seed = run.FIRST+g*9
        assert traces['online',seed]==traces['initial',seed]
        a,b = [traces[k,seed] for k in ('online','original')]
        assert a['prefix']==b['prefix']
        for x,y in zip(a['trace'],b['trace'],strict=True):
            assert x['obs']==y['obs'] and x['encoder']==y['encoder']
            if x['issued']!=y['issued']:
                break
    d['contrasts'] = {k:earlier.study.prior.audit.matched.contrast('online',k,groups,traces,waits)
                      for k in ('initial','original')}
    earlier.base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)


if __name__=='__main__':
    if len(sys.argv)==2 and sys.argv[1] in MODES:
        audit(sys.argv[1])
    else:
        main()
