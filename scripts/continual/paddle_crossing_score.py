"""CL1074. Reconstruct every controller and verify four independent replications."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from statistics import mean,median
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch

from . import paddle_crossing as run,unbroken_response_score as check
from .paddle_crossing import ROOT,ROLES,prior,play
from .unbroken_response_score import base,full,replay,sim


def verify(g):
    begin = process_time()
    view = SimpleNamespace(path=run.path,source=prior.source,setup=run.setup)
    original = replay.verify
    def one(slot,roles,forecast):
        role, = roles
        def offers(i):
            for item in prior.offers(i):
                item[0][0]['flex'] = role!='rigid'
                yield item
        with patch.object(play,'offers',offers):
            return original(slot,roles,forecast)
    with patch.multiple(check,run=view,ROLES=ROLES),patch.object(replay,'verify',one):
        records,updates,_ = check.verify(g)
    data = sim.play.read(run.path(g))
    diagonal = [r for r in data if r['role']==ROLES[g]]
    previous = [r for r in sim.play.read(prior.path(g)) if r['role']=='carry']
    for a,b in zip(diagonal,previous,strict=True):
        for name in ('warm','idle','x','cue','prefix','trace','detections','contacts','lesson','end'):
            assert a[name]==b[name],(name,g,a['seed'])
    starts = {}
    for k in ROLES:
        history = [r for r in data if r['role']==k]
        starts[k] = check.earlier.startup(history)
        for a,b in zip(history,previous,strict=True):
            assert all(a[f]==b[f] for f in ('sign','seed','angle','mode','level','offer','warm'))
    return records,updates,starts,process_time()-begin


def describe(rows):
    if not rows:
        return None
    summary = full.summary(rows)
    values = []
    for i in range(3):
        v = [r['contacts'][i] for r in rows if len(r['contacts'])>i]
        values.append(dict(n=len(v),speed=median(x[0] for x in v),rise=median(x[1] for x in v),
                           positive=sum(x[0]>0 for x in v)) if v else dict(n=0))
    return dict(summary,contacts=values,preparation=sum(r['recovery']['blade']['flag'] for r in rows))


def grade(groups):
    assert all(len(v)==32 for v in groups.values())
    common = set.intersection(*[{r['seed'] for r in v if r['gate'] is not None} for v in groups.values()])
    scores = {k:dict(all=describe(v),first=describe([r for r in v if not r['offer']]),
                     common=describe([r for r in v if r['seed'] in common]),
                     cells=[describe([r for r in v if r['group']==g]) for g in range(4)])
              for k,v in groups.items()}
    def change(name):
        return [sum(scores[k]['cells'][i][name]*(1 if k in ('fast','rigid') else -1) for k in ROLES)
                for i in range(4)]
    changes = {k:change(k) for k in ('pair','all_active','triple','misses')}
    x,y = changes['pair'],changes['all_active']
    passed = sum(a>0 and b>0 for a,b in zip(x,y,strict=True))>=3 and min(sum(x)-max(x),sum(y)-max(y))>0
    return dict(scores=scores,common=sorted(common),changes=changes,passed=passed)


def main():
    begin = process_time()
    old = prior.ROOT/'results.json'
    files = {Path(__file__),Path(run.__file__),old,ROOT/'PROTOCOL.md',*[run.path(g) for g in range(4)]}
    files.update(map(Path,json.loads(old.read_text())['pins']))
    groups,waits = ({k:[] for k in ROLES} for _ in range(2))
    holds,updates,starts,cpu = [],[],[],0.
    with ProcessPoolExecutor(4) as pool:
        for g,(records,writes,initial,elapsed) in enumerate(pool.map(verify,range(4))):
            updates.append(writes)
            starts.append(initial)
            cpu += elapsed
            for k,m,h in records:
                (groups if h is not None else waits)[k].append(m)
                if h is not None:
                    holds.append(h)
            print('Replayed',g,flush=True)
    result = grade(groups)
    result.update(updates=updates,starts=starts,early={k:[r['seed'] for r in v
                  if r['write'] is not None and r['write']<0] for k,v in groups.items()},
                  held={k:[r['seed'] for r in v if r['allowed'] or r['wrote']] for k,v in waits.items()})
    base.save(ROOT,files,result,groups,waits,holds,cpu+process_time()-begin)
    print(result['passed'],result['changes'],len(result['common']),result['cpu'])
    for k,r in result['scores'].items():
        print(k,[(v['misses'],v['pair'],v['triple'],v['all_active']) for v in r['cells']])


if __name__=='__main__':
    main()
