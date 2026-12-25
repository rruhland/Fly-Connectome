"""CL1093. Independently reconstruct available travel and the soft endpoint."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from . import early_request as normal,early_request_score as earlier,return_posture as run
from .return_posture import ROOT,ROLES,panel
from . import first_write_frontier as lin
from .early_request_score import base,sim,describe,timing,flight,check

ALL = (*ROLES,'early','local')
STEP = lin.STEP


def references(trace,origin):
    return np.array([t['issued'][1:4] for t in trace])-origin


def validate(trace,origin,goal,taps):
    counts = 0
    scale = np.array([1.,.001,.001,.001,.001])
    ridge = np.diag([.35**2]+[4*.016**2]*4+[(8*STEP)**2])
    issued = references(trace,origin).sum(axis=1)
    for j,t in enumerate(trace):
        note = t['readout']
        if not note:
            continue
        np.testing.assert_allclose(note['goal'],goal,rtol=0,atol=1.e-12)
        p,a = lin.linearize(trace[:j+1],origin,taps,note['h'])
        underway = np.r_[p*scale,issued[j-1]]
        np.testing.assert_allclose(underway,note['pending'],rtol=0,atol=1.e-8)
        x = np.column_stack((a.T*scale/STEP,np.ones(a.shape[1])))
        target = np.r_[note['aim'],np.full(4,note['demand']),goal]
        update = x@np.linalg.solve(x.T@x+ridge,target-underway)
        np.testing.assert_allclose(update[:3],note['change'],rtol=0,atol=1.e-8)
        counts += 1
    return counts


def travel(r):
    if not any(t['readout'] for t in r['trace']) or len(r['contacts'])<2:
        return None
    j = int(np.ceil(30*r['contacts'][1]['time']-1.e-9))+14
    origin = np.array(r['prefix']['origin'][1:4])
    u = np.array(r['trace'][j]['issued'][1:4])
    assert r['trace'][j]['i']/30<r['contacts'][1]['time']+1.e-9
    return float((34+(u-np.maximum(origin,0))/STEP).sum())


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
    counts = {'early':[dict(travel=travel(b)) for b in prior]}
    for k in ROLES:
        errors = []
        counts[k] = []
        for r in (r for r in rows if r['role']==k):
            goal = np.clip(sum(errors)/(1+len(errors)),-24*STEP,24*STEP) if k=='correct' else 0.
            if not r['offer']:
                assert r['trace']==next(b['trace'] for b in rows if b['role']=='neutral')
            origin = np.array(r['prefix']['origin'][1:4])
            n = validate(r['trace'],origin,goal,taps)
            label = next((t['effect']['label'] for t in r['trace']
                          if t['effect']['n']==2 and t['effect']['label']),None)
            error = None
            if label:
                error = goal-references(r['trace'],origin)[label['index']-1].sum()
                errors.append(error)
            counts[k].append(dict(n=n,goal=goal,error=error,travel=travel(r)))
    return records,writes,starts,counts,process_time()-start


def screen(d,groups):
    result = {}
    def compare(a,b):
        v = [[r for r in groups[k] if r['offer']] for k in (a,b)]
        return earlier.full.compare(*v,earlier.full.strongest(v[0]+v[1]))
    for k in ROLES:
        delta = compare(k,'early')
        matched = d if k=='correct' else d['neutral']
        m = matched['motion']['early']['measured']
        result[k] = dict(gain=delta['pair']['net']>=2 and delta['pair']['drop_best_group']>0,
                         retained=not delta['pair']['losses'],
                         motion=all(m[k][f]<=1.1*m['early'][f] for f in ('fast','jerk')),
                         hits=d['statistics'][k]['all']['all_active']>=d['statistics']['early']['all']['all_active'],
                         starts=matched['checks']['early']['permission'] and
                            len(d['prep'][k]['flags'])<=len(d['prep']['early']['flags']))
    delta = compare('correct','neutral')
    result['correct']['learned'] = delta['pair']['drop_best_group']>0 and not delta['pair']['losses']
    return result


def main():
    begin = process_time()
    old = normal.ROOT/'results.json'
    previous = json.loads(old.read_text())
    files = {Path(__file__),ROOT/'PROTOCOL.md',old,Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),
             lin.FILTERS,Path(lin.__file__),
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
    arms = ('neutral','early')
    subset = {k:[dict(r) for r in groups[k]] for k in arms}
    base.match(subset,traces,arms)
    d['neutral'] = base.contrast(subset,{k:waits[k] for k in arms},[r for r in holds if r['role'] in arms],arms)
    d['screen'] = screen(d,groups)
    d['passed'] = {k:all(v.values()) for k,v in d['screen'].items()}
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-begin)
    print(d['screen'],d['cpu'])
    for k,r in d['statistics'].items():
        print(k,[(j,v['second'],v['pair'],v['all_active']) for j,v in r.items()])


if __name__=='__main__':
    main()
