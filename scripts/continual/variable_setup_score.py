"""CL1012. Replay the two full streams, then compare corrections at identical views."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import variable_setup as run, camera_carry_score as base, view_control_score as control
from .variable_setup import ROOT, ROLES, SCHEDULE, SIDE
from .camera_carry_score import replay, load, full, sim, prior, start


def forecast(history,r,model):
    return (control.forecast if r['role']=='shadow' else base.forecast)(history,r,model)


def verify(g):
    begin = process_time()
    with run.study():
        records,_ = replay.verify(g,ROLES,forecast)
    for (k,m,h),r in zip(records,sim.play.read(run.path(g)),strict=True):
        assert (k,m['seed'])==(r['role'],r['seed'])
        j = r['offer']
        if not j:
            _,stops = run.base.calibration()
            obs = np.array([r['warm'][i-1]['measured'] for i in stops])
            np.testing.assert_allclose(r['x']['q'],np.rint(obs/start.fit.STEP)*start.fit.STEP,atol=1e-10)
        else:
            assert not r['warm'] and r['x']['views'] is None and not r['x']['q']
        m['visible'] = r['x']['wrist'] is not None
        if h is not None:
            m.update(event=base.event(SCHEDULE[g],j),category=prior.category(SCHEDULE[g],j),
                     moved=bool(j and SIDE[g][j]!=SIDE[g][j-1]))
        else:
            assert j==len(SCHEDULE[g])
    return records,process_time()-begin


def classify(rows,metrics):
    labels = Counter()
    for r in rows:
        if r['level'] is None:
            continue
        if r['lesson']['adjusted'] is None:
            labels['none'] += 1
        else:
            labels['success' if full.counts(metrics[r['seed']])['pair'] else 'failure'] += 1
    return dict(labels)


def main():
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',*[run.path(g) for g in range(4)],
             *[Path(m.__file__) for m in (run,run.base,run.control,base,control)]}
    for parent in (base,control):
        old = load(parent.ROOT/'results.json',files)
        files.update(map(Path,old['pins']))
    groups,waits = ({k:[] for k in ROLES} for _ in range(2))
    holds,cpu = [],0.
    traces,data,first = {},[],[]
    with ProcessPoolExecutor(4) as pool:
        for g,(records,elapsed) in enumerate(pool.map(verify,range(4))):
            cpu += elapsed
            for k,m,h in records:
                if h is None:
                    waits[k].append(m)
                else:
                    groups[k].append(m)
                    holds.append(h)
            rows = sim.play.read(run.path(g))
            traces.update({(r['role'],r['seed']):r for r in rows})
            a,b = ([r for r in rows if r['role']==k] for k in ROLES)
            first.append(control.divergence(a,b))
            with patch.object(control,'SCHEDULE',SCHEDULE):
                labels = control.diagnose(a,{r['seed']:r for r in groups['nearest']})
            for j,label in enumerate(labels,1):
                label['back'] = prior.category(SCHEDULE[g],j)=='return' and SCHEDULE[g][j]=='A'
            data.append(labels)
    assert all(len(v)==48 for v in groups.values()) and all(len(v)==4 for v in waits.values())
    base.match(groups,traces,ROLES)
    result = base.contrast(groups,waits,holds,ROLES)
    events,admitted = {},{}
    for k,v in groups.items():
        admitted[k] = classify([r for r in traces.values() if r['role']==k],{r['seed']:r for r in v})
        events[k] = {e:full.summary([r for r in v if r['event']==e]) for e in ('grip','wrist','repeat')}
        events[k]['external'] = full.summary([r for r in v if r['moved']])
    result.update(events=events,admitted=admitted,first=first,data=data,diagnostic=control.summary(sum(data,[])))
    base.save(ROOT,files,result,groups,waits,holds,cpu+process_time()-begin)
    print(result['checks'],result['cpu'],first,result['diagnostic']['all'],admitted)
    for name,v in result['parts'].items():
        print(name,[(k,r['n'],r['pair'],r['triple'],r['all_active'],r['misses'],round(r['tilt'],2))
                    for k,r in v['scores'].items()])


if __name__=='__main__':
    main()
