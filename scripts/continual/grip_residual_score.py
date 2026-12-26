"""CL1311. Reconstruct grip and the previous optical and body lessons in order."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
from time import process_time
from unittest.mock import patch

from . import grip_residual as run,soft_turn_score as prior
from .grip_residual import ROOT,ROLES
from .soft_turn_score import parent,sim,report,base


def forecast(history,r,model):
    audit = parent.original
    cue = audit.panel.continuous.base.forecast(history,dict(r,role='anchor'),model)
    residuals = []
    if r['role']=='online':
        for h in history:
            angle = h['lesson']['adjusted']
            pitch = audit.replay.pitch(h)
            if h['cue']['method']=='relative' and pitch is not None and angle is not None:
                residuals.append(angle-pitch-h['cue']['visual'])
    shift = sum(residuals)/(1+len(residuals))
    return dict(cue,visual=cue['estimate'],bias=shift,estimate=cue['estimate']+shift)


def verify(g):
    with (patch.multiple(prior,run=run,ROLES=ROLES),patch.object(parent.original.height,'forecast',forecast)):
        return prior.verify(g)


def first(traces,g):
    for j in range(8):
        seed = run.FIRST+9*g+j
        a,b = [traces[k,seed] for k in ROLES]
        if a['prefix']!=b['prefix']:
            assert j and a['x']==b['x'] and a['cue']['visual']==b['cue']['visual']
            assert a['cue']['bias']!=b['cue']['bias']
            return dict(seed=seed,bias=a['cue']['bias'])
        assert a['trace']==b['trace']


def main():
    earlier = report.earlier
    src = run.prior.ROOT/'results.json'
    old = json.loads(src.read_text())
    files = {Path(__file__),Path(run.__file__),src,Path(prior.__file__),ROOT/'PROTOCOL.md',
             *map(Path,old['pins']),*[run.path(g) for g in range(4)]}
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = earlier.panel.panel.collect(pool.map(verify,range(4)),ROLES)
    start = process_time()
    traces = {(r['role'],r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))}
    d['first'] = [first(traces,g) for g in range(4)]
    for key,name,source in [('online','nearest',run.prior),('original','original',run.prior.prior)]:
        groups[name] = [dict(r,role=name) for r in old['groups'][key]]
        waits[name] = old['waits'][key]
        traces.update({(name,r['seed']):r for g in range(4)
                       for r in sim.play.read(source.path(g)) if r['role']=='online'})
    with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
        d['statistics'] = earlier.study.panel.summarize(groups,waits,traces)
    for name,s in d['statistics'].items():
        rows = groups[name]
        raw = [traces[name,r['seed']] for r in rows]
        s['turns'] = prior.turns(raw)
        s['tracking'] = [report.inspect(r,'clean') for r in raw]
        s['rooms'] = [base.count([r for r in rows if r['group']==g]) for g in range(4)]
        s['phases'] = {k:base.count([r for r in rows if r['offer'] in when]) for k,when in
                       dict(first=[0],turn=[2,5],later=[1,3,4,6,7],restored=[6,7]).items()}
        s['second'] = [r['seed'] for r in rows if r['active'][1:2]==[True]]
        s['grip'] = {k:mean(abs(r['estimate']-r['angle']) for r in raw if r['offer'] in idx)
                     for k,idx in dict(first=[0],later=range(1,8),remount=[3,6],restored=[6,7]).items()}
        print(name,s['all'],s['sustained'],s['grip'],flush=True)
    d['contrasts'] = {a+'-'+b:earlier.study.prior.audit.matched.contrast(a,b,groups,traces,waits)
                      for a in ROLES for b in groups if a!=b}
    earlier.base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)


if __name__=='__main__':
    main()
