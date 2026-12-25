"""CL1091. Validate the dense periodic kernel and cross-drop optical lessons."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from . import early_request as normal,early_request_score as earlier,cycle_prior as run
from .cycle_prior import ROOT,ROLES,panel
from . import first_write_frontier as lin
from .early_request_score import base,sim,describe,timing,flight,check

ALL = (*ROLES,'early','local')
GRAVITY = Path('artifacts/cl666_motion_frame/results.json')


def kernel(n,period):
    lag = np.arange(n)
    return .15*np.eye(n)+.85*np.cos(2*np.pi*(lag[:,None]-lag)/period)


def validate(trace,origin,period,taps):
    counts = 0
    scale = np.array([1.,.001,.001,.001,.001])
    ridge = np.diag([.35**2]+[4*.016**2]*4)
    for j,t in enumerate(trace):
        note = t['readout']
        if not note:
            continue
        np.testing.assert_allclose(note['period'],period,rtol=0,atol=1.e-12)
        p,a = lin.linearize(trace[:j+1],origin,taps,note['h'])
        np.testing.assert_allclose(p*scale,note['pending'],rtol=0,atol=1.e-8)
        x = a.T*scale/lin.STEP
        w = np.kron(kernel(len(x)//3,period),np.eye(3))
        target = np.r_[note['aim'],np.full(4,note['demand'])]
        update = w@x@np.linalg.solve(x.T@w@x+ridge,target-p*scale)
        np.testing.assert_allclose(update[:3],note['change'],rtol=0,atol=1.e-8)
        counts += 1
    return counts


def verify(g):
    start = process_time()
    with patch.multiple(check,run=run,ROLES=ROLES),patch.object(flight,'inputs',earlier.inputs):
        records,writes,_ = check.verify(g)
    rows = sim.play.read(run.path(g))
    prior = [r for r in sim.play.read(normal.path(g)) if r['role']=='early']
    starts = earlier.earlier.startup(rows+prior)
    for k in ROLES:
        ratios = []
        for r,b in zip((r for r in rows if r['role']==k),prior,strict=True):
            assert all(r[f]==b[f] for f in ('seed','level','angle','mode','warm','offer','sign'))
            law = sum(ratios)/len(ratios) if ratios else .8
            t = next((t for t in r['trace'] if t['opening']),None)
            if t:
                p = t['effect']['request']
                np.testing.assert_allclose([t['opening']['ratio'],t['opening']['rise']],
                                           [law,-p['incoming']*law],atol=1.e-12,rtol=0.)
            lesson = next((t['effect']['ratio'] for t in r['trace'] if t['effect']['ratio'] is not None),None)
            if lesson is not None:
                ratios.append(lesson)
    taps = lin.kernels(json.loads(lin.FILTERS.read_text()))
    gravity = -json.loads(GRAVITY.read_text())['symmetric'][0][3]
    initial = 60*np.sqrt(.32/gravity)
    counts = {}
    for k in ROLES:
        labels = []
        counts[k] = []
        for r in (r for r in rows if r['role']==k):
            period = sum(labels)/len(labels) if k=='adapt' and labels else initial
            if not r['offer']:
                assert r['trace']==next(b['trace'] for b in rows if b['role']=='fixed')
            n = validate(r['trace'],np.array(r['prefix']['origin'][1:4]),period,taps)
            lesson = next((60*t['effect']['label']['outgoing']/gravity for t in r['trace']
                           if t['effect']['n']==1 and t['effect']['label']),None)
            if lesson is not None:
                labels.append(lesson)
            counts[k].append(dict(n=n,period=period,lesson=lesson))
    return records,writes,starts,counts,process_time()-start


def screen(d):
    delta = d['parts']['later']['changes']
    result = dict(new_pair=delta['early']['pair']['net']>=2,
                  learning=delta['fixed']['pair']['drop_best_group']>0)
    for k in ('early','fixed'):
        m = d['motion'][k]['measured']
        result[k+'_motion'] = all(m['adapt'][f]<=1.1*m[k][f] for f in ('fast','jerk'))
        result[k+'_retain'] = not delta[k]['pair']['losses']
        result[k+'_hits'] = d['statistics']['adapt']['all']['all_active']>=d['statistics'][k]['all']['all_active']
        result[k+'_start'] = d['checks'][k]['permission'] and len(d['prep']['adapt']['flags'])<=len(d['prep'][k]['flags'])
    return result


def main():
    begin = process_time()
    old = normal.ROOT/'results.json'
    previous = json.loads(old.read_text())
    files = {Path(__file__),ROOT/'PROTOCOL.md',old,Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),
             lin.FILTERS,Path(lin.__file__),GRAVITY,
             *[run.path(i) for i in range(4)],*map(Path,previous['pins'])}
    groups,waits = ({k:[] for k in ALL} for _ in range(2))
    for key,target in [('groups',groups),('waits',waits)]:
        for k in ALL[2:]:
            target[k] = previous[key][k]
    traces,updates,starts,counts,cpu = {},[],[],[],0.
    holds = [r for r in previous['holds'] if r['role'] in ALL[2:]]
    with ProcessPoolExecutor(4) as pool:
        for g,(records,writes,initial,n,elapsed) in enumerate(pool.map(verify,range(4))):
            cpu += elapsed
            starts.append(initial)
            updates.append(writes)
            counts.append(n)
            for k,m,h in records:
                (groups if h is not None else waits)[k].append(m)
                if h is not None:
                    holds.append(h)
            for p in (run.path(g),panel.path(g),normal.path(g)):
                traces.update({(r['role'],r['seed']):r for r in sim.play.read(p) if r['role'] in ALL})
            print('Replayed',g,flush=True)
    base.match(groups,traces,ALL)
    d = base.contrast(groups,waits,holds,ALL)
    info = {key:timing(t) for key,t in traces.items() if t['level'] is not None}
    d.update(updates=updates,starts=starts,counts=counts,
             statistics={k:describe(v,info) for k,v in groups.items()},
             timing={k:[info[k,r['seed']] for r in v] for k,v in groups.items()})
    d['screen'] = screen(d)
    d['passed'] = all(d['screen'].values())
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-begin)
    print(d['screen'],d['cpu'])
    for k,r in d['statistics'].items():
        print(k,[(j,v['second'],v['pair'],v['all_active']) for j,v in r.items()])


if __name__=='__main__':
    main()
