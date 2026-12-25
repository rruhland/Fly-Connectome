"""CL1098. Reconstruct tilt, motion and the counterfactual controls."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from statistics import median
from time import process_time
from unittest.mock import patch
import numpy as np
from . import tilt_remainder as run,one_setup_score as prior,first_write_frontier as lin
from .tilt_remainder import ROLES,ROOT,desk
from .one_setup_score import check,sim,flight,parent,base

ALL = (*ROLES,'carry')


def validate(r,taps):
    origin = np.array(r['prefix']['origin'][1:4])
    a = r['estimate']
    offset = a+sum(origin) if r['role']=='residual' else (np.sign(a)*2.5 if abs(a)>33*lin.STEP else 0)
    for j,t in enumerate(r['trace']):
        v = t['readout']
        if v:
            goal = np.clip(v['aim']-offset,-4.,4.)
            np.testing.assert_allclose([offset,goal],[v['offset'],v['corrected']],atol=1.e-12,rtol=0.)
            lin.verify(dict(v,aim=goal),lin.linearize(r['trace'][:j+1],origin,taps,v['h']))
    return float(offset)


def verify(g):
    start = process_time()
    with patch.multiple(check,run=run,ROLES=ROLES),patch.object(flight,'inputs',parent.inputs):
        records,writes,_ = check.verify(g)
    rows = sim.play.read(run.path(g))
    refs = [r for r in sim.play.read(desk.path(g)) if r['role']=='carry']
    taps = lin.kernels(json.loads(lin.FILTERS.read_text()))
    for k,r,h in records:
        if h is not None:
            r['event'] = r['category'] = 'repeat' if r['offer'] else 'cold'
    labels = {}
    for k in ROLES:
        lessons = []
        for r,b in zip((r for r in rows if r['role']==k),refs,strict=True):
            assert all(r[f]==b[f] for f in ('seed','level','angle','mode','warm','offer','sign'))
            offset = validate(r,taps)
            ratio = prior.law('carry',lessons)
            cue = next((t['opening'] for t in r['trace'] if t['opening']),None)
            if cue:
                assert abs(cue['ratio']-ratio)<1e-12
            lesson = next((t['effect']['ratio'] for t in r['trace'] if t['effect']['ratio'] is not None),None)
            labels[k,r['seed']] = dict(prior.timing(r),offset=offset,ratio=ratio,lesson=lesson,n=len(lessons))
            if lesson is not None:
                lessons.append(lesson)
    return records,writes,parent.earlier.startup(rows+refs),labels,process_time()-start


def metrics(v,traces):
    live = [traces[r['role'],r['seed']] for r in v if r['gate'] is not None]
    second = [r['contacts'][1] for r in live if len(r['contacts'])>=2]
    return dict(prior.summarize(v),second_n=len(second),
                edge=sum(r['end']=='edge' and len(r['contacts'])==2 for r in live),
                y_mm_s=median(abs(h['outgoing'][1])*1000 for h in second) if second else None,
                speed=median(h['speed']*1000 for h in second) if second else None)


def screen(contrasts):
    d = contrasts['carry']
    a = d['changes']
    b = contrasts['generic_tilt']['changes']
    return dict(pairs=a['pair']['net']>=2 and a['pair']['drop_best_group']>0,
                hits=a['active']['net']>=0,motion=d['checks']['motion'],starts=d['checks']['starts'],
                specific=all(b[k]['net']>0 for k in ('active','pair')))


def main():
    begin = process_time()
    old = desk.ROOT/'results.json'
    data = json.loads(old.read_text())
    files = {Path(__file__),ROOT/'PROTOCOL.md',old,Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),
             Path(lin.__file__),lin.FILTERS,*[run.path(i) for i in range(4)],*map(Path,data['pins'])}
    groups,waits = ({k:[] for k in ALL} for _ in range(2))
    groups['carry'],waits['carry'] = data['groups']['carry'],data['waits']['carry']
    holds = [r for r in data['holds'] if r['role']=='carry']
    starts,updates,traces,cpu = [],[],{},0.
    with ProcessPoolExecutor(4) as pool:
        for g,(records,writes,calibration,receipts,elapsed) in enumerate(pool.map(verify,range(4))):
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
            for p in (run.path(g),desk.path(g)):
                traces.update({(r['role'],r['seed']):r for r in sim.play.read(p) if r['role'] in ALL})
            print('Replayed',g,flush=True)
    stats = {}
    for k,v in groups.items():
        stats[k] = dict(all=metrics(v,traces),first=metrics([r for r in v if not r['offer']],traces),
                        later=metrics([r for r in v if r['offer']],traces),
                        cells=[metrics([r for r in v if r['group']==g],traces) for g in range(4)],
                        flags=[r['seed'] for r in v+waits[k] if r['recovery']['blade']['flag']])
    contrasts = {k:prior.compare('residual',k,groups,traces,waits) for k in ALL[1:]}
    checks = screen(contrasts)
    d = dict(starts=starts,updates=updates,statistics=stats,contrasts=contrasts,
             checks=checks,passed=all(checks.values()))
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-begin)
    print(d['cpu'],checks)
    for k,v in stats.items():
        print(k,v['all'])


if __name__=='__main__':
    main()
