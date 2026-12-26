"""CL1341. Verify the visual-only control and compare it with lessons from previous flights."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np

from . import flight_credit as run, changing_arm_score as body
from .changing_arm_score import report,sim,base,fit,panel

ROOT = run.ROOT


def forecast(history,r,model):
    return panel.ref.original.panel.continuous.base.forecast(history,dict(r,role='anchor'),model)


def audit(module):
    with (run.comparison(module),patch.object(panel.ref.original.height,'forecast',forecast),
          patch.object(body,'run',module),patch.object(body,'ROOT',module.ROOT)):
        if module is run.long:
            body.audit('initial')
        else:
            with patch.multiple(panel,run=module,ROOT=module.ROOT,check=body.check,fit=fit):
                panel.audit('initial')


def summarize(module,groups,traces,waits):
    earlier = report.earlier
    with patch.object(earlier.study.panel.run,'LEVEL',module.LEVEL):
        stats = earlier.study.panel.summarize(groups,waits,traces)
    for name,s in stats.items():
        rows = groups[name]
        raw = [traces[name,r['seed']] for r in rows]
        for t in raw:
            if name=='vision':
                assert t['cue']['method']!='flight'
        phases = dict(first=[0],second=[1],early=[0,1,2],changed=[3,4,5],back=[6,7],onset=[3,6])
        s['phases'] = {k:base.count([r for r in rows if r['offer'] in ids]) for k,ids in phases.items()}
        s['rooms'] = [base.count([r for r in rows if r['group']==g]) for g in range(4)]
        s['second'] = [r['seed'] for r in rows if r['active'][1:2]==[True]]
        s['pairs'] = [r['seed'] for r in rows if r['active'][1:3]==[True,True]]
        s['third'] = sum(len(t['contacts'])>=3 for t in raw)
        s['lateral'] = float(np.mean([abs(t['contacts'][0]['outgoing'][1]) for t in raw if t['contacts']]))
        s['flight'] = [t['seed'] for t in raw if t['cue']['method']=='flight']
        s['corrections'] = [t['cue']['estimate'] for t in raw]
        print(module.__name__,name,s['all'],s['sustained'],s['lateral'],flush=True)
    for g in range(4):
        first = module.FIRST+9*g
        assert traces['online',first]==traces['vision',first]
    movement = earlier.study.prior.audit.matched.contrast('online','vision',groups,traces,waits)
    return dict(statistics=stats,contrast=movement,groups=groups,waits=waits)


def main():
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(run.__file__)}
    result,cpu = {},0.
    for module in run.MODULES:
        k = 'long' if module is run.long else 'short'
        src = module.ROOT/'results.json'
        old = json.loads(src.read_text())
        files.update({src,*map(Path,old['pins'])})
        tag = 'initial' if k=='long' else 'follow'
        a = ROOT/k/'initial/audit.json'
        if not a.exists():
            audit(module)
        start = process_time()
        files.add(a)
        data = json.loads(a.read_text())
        for p,h in data['pins'].items():
            assert sha256(Path(p).read_bytes()).hexdigest()==h
            files.add(Path(p))
        groups = dict(online=[dict(r,role='online') for r in old['groups'][tag]],
                      vision=[dict(r,role='vision') for r in data['records']])
        waits = dict(online=old['waits'][tag],vision=data['waits'])
        with patch.object(module,'MODE','initial'):
            traces = {('online',r['seed']):r for g in range(4) for r in sim.play.read(module.path(g))}
        with run.comparison(module):
            traces.update({('vision',r['seed']):r for g in range(4) for r in sim.play.read(module.path(g))})
        result[k] = summarize(module,groups,traces,waits)
        cpu += data['cpu']+process_time()-start
    result.update(cpu=cpu,pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
                                for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(cpu)


if __name__=='__main__':
    if len(sys.argv)==2:
        audit(run.MODULES[int(sys.argv[1])])
    else:
        main()
