"""CL1117. Reconstruct each drift update separately from actuator replay."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from . import drift_memory as run, tilt_remainder as always, tilt_remainder_score as tilt
from .tilt_remainder_score import base, check, flight, lin, parent, prior, sim
from .drift_memory import desk

REFERENCES = {'carry':desk, 'residual':always}


def audit(history, taps, spot=None):
    lessons, labels = [], {}
    memory = None
    for j,r in enumerate(history):
        mode = r['role']
        assert r['offer']==j
        origin = np.array(r['prefix']['origin'][1:4])
        error = r['estimate']+sum(origin)
        offset = error if memory is not None and np.sign(error)*memory>.16 else 0.
        if spot is not None:
            view = spot[r['seed']]
            assert view==r['opticalReturn']
            target = view.get('forecast',{}).get(mode) if view['n'] else None
            offset = error if target is not None and target*np.sign(error)>1 else 0.
        for i,t in enumerate(r['trace']):
            v = t['readout']
            if v:
                goal = np.clip(v['aim']-offset,-4.,4.)
                np.testing.assert_allclose([offset,goal],[v['offset'],v['corrected']],atol=1.e-12,rtol=0.)
                lin.verify(dict(v,aim=goal),lin.linearize(r['trace'][:i+1],origin,taps,v['h']))
        ratio = prior.law('carry',lessons)
        cue = next((t['opening'] for t in r['trace'] if t['opening']),None)
        if cue:
            assert abs(cue['ratio']-ratio)<1e-12
        lesson = next((t['effect']['ratio'] for t in r['trace'] if t['effect']['ratio'] is not None),None)
        first = next((t['obs']['drift']['early_y'] for t in r['trace']
                      if t['started'] and t['obs']['drift']['early_y'] is not None),None)
        labels[mode,r['seed']] = dict(prior.timing(r),offset=offset,ratio=ratio,lesson=lesson,
                                      n=len(lessons),prior=memory,drift=first)
        if lesson is not None:
            lessons.append(lesson)
        if spot is not None:
            labels[mode,r['seed']].update(prior=view,drift=None)
        elif first is not None:
            if memory is None:
                memory = first
            elif mode=='drift':
                memory = (memory+first)/2
    return labels


def verify(g, module, forecast):
    from importlib import import_module
    run = import_module(module)
    ROLES = run.ROLES
    start = process_time()
    with patch.multiple(check,run=run,ROLES=ROLES),patch.object(flight,'inputs',parent.inputs):
        records,writes,_ = check.verify(g)
    rows = sim.play.read(run.path(g))
    taps = lin.kernels(json.loads(lin.FILTERS.read_text()))
    for k,r,h in records:
        if h is not None:
            r['event'] = r['category'] = 'repeat' if r['offer'] else 'cold'
    labels = {}
    refs = [r for r in sim.play.read(desk.path(g)) if r['role']=='carry']
    for k in ROLES:
        history = [r for r in rows if r['role']==k]
        labels.update(audit(history,taps,forecast(history) if forecast else None))
        for r,b in zip(history,refs,strict=True):
            assert all(r[f]==b[f] for f in ('seed','level','angle','mode','warm','offer','sign'))
            if not r['offer']:
                assert all(t['issued']==u['issued'] for t,u in zip(r['trace'],b['trace'],strict=True))
    return records,writes,parent.earlier.startup(rows),labels,process_time()-start


def main(run=run,forecast=None,extra=()):
    ROLES,ROOT = run.ROLES,run.ROOT
    candidate = ROLES[0]
    begin = process_time()
    files = {*extra,Path(__file__),ROOT/'PROTOCOL.md',Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),
             *[run.path(i) for i in range(4)]}
    groups,waits = ({k:[] for k in ROLES} for _ in range(2))
    starts,updates,traces,cpu,holds = [],[],{},0.,[]
    for k,module in REFERENCES.items():
        old = module.ROOT/'results.json'
        data = json.loads(old.read_text())
        files.update({old,*map(Path,data['pins'])})
        groups[k],waits[k] = data['groups'][k],data['waits'][k]
        holds.extend(r for r in data['holds'] if r['role']==k)
    with ProcessPoolExecutor(4) as pool:
        for g,(records,writes,calibration,receipts,elapsed) in enumerate(pool.map(partial(verify,module=run.__name__,forecast=forecast),range(4))):
            starts.append(calibration)
            updates.append(writes)
            cpu += elapsed
            for k,r,h in records:
                if h is None:
                    assert not r['allowed'] and not r['wrote']
                    waits[k].append(r)
                else:
                    assert r['write'] is None or r['write']>=0
                    groups[k].append(dict(r,receipt=receipts[k,r['seed']]))
                    holds.append(h)
            for module in (run,*REFERENCES.values()):
                traces.update({(r['role'],r['seed']):r for r in sim.play.read(module.path(g))
                               if r['role'] in groups})
    stats = {}
    for k,v in groups.items():
        stats[k] = dict(all=tilt.metrics(v,traces),first=tilt.metrics([r for r in v if not r['offer']],traces),
                        later=tilt.metrics([r for r in v if r['offer']],traces),
                        cells=[tilt.metrics([r for r in v if r['group']==g],traces) for g in range(4)],
                        flags=[r['seed'] for r in v+waits[k] if r['recovery']['blade']['flag']])
    contrasts = {k:prior.compare(candidate,k,groups,traces,waits) for k in groups if k!=candidate}
    a = contrasts['carry']
    tests = dict(pairs=a['changes']['pair']['net']>=2,retained=not a['changes']['second']['losses'],
                 motion=a['checks']['motion'],starts=a['checks']['starts'],
                 replicated=a['changes']['pair']['drop_best_group']>0,
                 updates=contrasts['first']['changes']['pair']['net']>0)
    d = dict(starts=starts,updates=updates,statistics=stats,contrasts=contrasts,
             checks=tests,passed=all(tests.values()))
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-begin)
    print(d['cpu'],tests)
    for k,v in stats.items():
        print(k,v['all'])


if __name__=='__main__':
    main()
