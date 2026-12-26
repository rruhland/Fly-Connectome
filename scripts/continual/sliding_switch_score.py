"""CL1296. Verify optical adaptation and every motor change under mixed rebounds."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from . import sliding_switch as run, sliding_skill_score as skill
from .sliding_drop_score import report,parent,cycle,original,prior,linear,paired,sim,base,blend
from .sliding_switch import ROOT,ROLES

optical = prior.audit


def audit(rows,g,role):
    name = rows[0]['role']
    if name=='broad':
        return parent.parent.audit(rows,g,role)
    with patch.object(prior.old,'restore',lambda *_:run.INITIAL):
        return optical(rows,g,'shared' if name=='constant' else 'recall')


def verify(g):
    start = process_time()
    with (patch.object(cycle.replay.score.audit,'PLANT',parent.ACTUATOR),
          patch.multiple(original,run=run,ROLES=ROLES),patch.object(prior,'audit',audit),
          patch.object(prior.quiet.audit,'blade',base.geometry),
          patch.multiple(linear,linearize=paired.combined,verify=paired.check)):
        result = original.verify(g)
    raw = sim.play.read(run.path(g))
    for k in ROLES:
        rows = [r for r in raw if r['role']==k]
        parent.mechanical(rows,run.play.job.run.alternate(g))
        audit(rows,g,'shared')
        if k=='broad':
            blend.check([dict(r,role='fresh') for r in rows])
        else:
            skill.check(rows,g,dict(w=run.weights(),training=[]))
            assert rows[0]['trace']==raw[0]['trace']
        assert not any(t['started'] for t in rows[-1]['trace'])
        for j,r in enumerate(rows):
            assert r['seed']==run.FIRST+g*9+j and r['level']==run.level(g,j)
            assert all(r[f]==raw[j][f] for f in ('seed','warm','release_z','framing','mode','angle','level'))
    return (*result[:-1],process_time()-start)


def main():
    earlier = report.earlier
    src = run.fit.ROOT/'results.json'
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),src,
             ROOT/'PROTOCOL.md',*map(Path,json.loads(src.read_text())['pins']),*[run.path(g) for g in range(4)]}
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = earlier.panel.panel.collect(pool.map(verify,range(4)),ROLES)
    start = process_time()
    traces = {(r['role'],r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))}
    with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
        d['statistics'] = earlier.study.panel.summarize(groups,waits,traces)
    for name,s in d['statistics'].items():
        rows = groups[name]
        s['tracking'] = [report.inspect(traces[name,r['seed']],'clean') for r in rows]
        s['rooms'] = [base.count([r for r in rows if r['group']==g]) for g in range(4)]
        s['phases'] = {k:base.count([r for r in rows if r['offer'] in when]) for k,when in
                       dict(first=[0],turn=[2,5],later=[1,3,4,6,7],restored=[6,7]).items()}
        s['second'] = [r['seed'] for r in rows if r['active'][1:2]==[True]]
        s['prior'] = [traces[name,r['seed']]['optical_prior'] for r in rows]
        s['error'] = {k:float(np.mean([abs(p-r['level']) for p,r in zip(s['prior'],rows,strict=True)
                                       if r['offer'] in when]))
                      for k,when in dict(turn=[2,5],later=[1,3,4,6,7]).items()}
        print(name,s['all'],s['sustained'],flush=True)
    d['contrasts'] = {k:earlier.study.prior.audit.matched.contrast('online',k,groups,traces,waits)
                      for k in ('constant','broad')}
    earlier.base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)


if __name__=='__main__':
    main()
