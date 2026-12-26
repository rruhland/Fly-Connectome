"""CL1308. Replay online blade lessons and joint commands in both conditions."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import flex_play as run, fitted_play_score as fit, sliding_switch_score as parent
from .flex_play import ROOT,ROLES
from .sliding_switch_score import report,sim,base,paired


def verify(g):
    start = process_time()
    read = sim.play.read
    def annotated(path):
        rows = read(path)
        if path==run.path(g):
            for k in ROLES:
                active = [r for r in rows if r['role']==k]
                a = active[0]
                blade = run.model.Flex(run.fit.learn.setup(a['warm'],a['calibration'],a['delay_ms']).weights())
                for r in active:
                    modes = blade.model()
                    np.testing.assert_allclose(modes,r['blade_fit'],rtol=0.,atol=1.e-9)
                    r['trace'][0]['response'] = fit.velocity(modes).tolist()
                    if k=='online':
                        ticks = [[t['obs']['now'],t['encoder'],t['started']] for t in r['trace']]
                        frames = [[d['gate']['stamp'],d['gate']['read'],d['face'],None]
                                  for d in r['detections'] if d['face']]
                        credit = run.teach(blade,ticks,frames)
                        assert credit==r['vibration']
                    else:
                        assert 'vibration' not in r
        return rows
    with (patch.object(sim.play,'read',annotated),patch.object(paired,'combined',fit.combined),
          patch.multiple(parent,run=run,ROLES=ROLES)):
        result = parent.verify(g)
    return (*result[:-1],process_time()-start)


def first(traces,g):
    for j in range(8):
        seed = run.FIRST+9*g+j
        a,b = (traces[k,seed] for k in ROLES)
        assert a['prefix']==b['prefix']
        for i,(t,u) in enumerate(zip(a['trace'],b['trace'],strict=True)):
            assert t['obs']==u['obs'] and t['encoder']==u['encoder']
            if t['issued']!=u['issued']:
                assert j and a['blade_fit']!=b['blade_fit']
                return dict(seed=seed,i=i)


def main():
    earlier = report.earlier
    src = ROOT.parent/'cl1307_relative_flex/results.json'
    control = run.prior.ROOT/'results.json'
    old = json.loads(control.read_text())
    fitter = run.fit.ROOT/'results.json'
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),src,
             ROOT/'PROTOCOL.md',control,fitter,Path(fit.__file__),Path(parent.__file__),
             *map(Path,json.loads(src.read_text())['pins']),*map(Path,json.loads(fitter.read_text())['pins']),*[run.path(g) for g in range(4)]}
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = earlier.panel.panel.collect(pool.map(verify,range(4)),ROLES)
    start = process_time()
    traces = {(r['role'],r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))}
    d['first'] = [first(traces,g) for g in range(4)]
    groups['table'] = [dict(r,role='table') for r in old['groups']['online']]
    waits['table'] = old['waits']['online']
    traces.update({('table',r['seed']):r for g in range(4)
                   for r in sim.play.read(run.prior.path(g)) if r['role']=='online'})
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
                      for k in ('locked','table')}
    earlier.base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)


if __name__=='__main__':
    main()
