"""CL1078. Reconstruct each player's calibration and uninterrupted updates."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from time import process_time
from unittest.mock import patch

from . import correlated_writes as run,unbroken_response_score as check,paddle_crossing_score as cross
from .correlated_writes import ROOT,ROLES,prior
from .unbroken_response_score import sim,base,full

ALL = (*ROLES,'carry')


def verify(g):
    start = process_time()
    with patch.multiple(check,run=run,ROLES=ROLES):
        records,updates,_ = check.verify(g)
    rows = sim.play.read(run.path(g))
    previous = [r for r in sim.play.read(prior.path(g)) if r['role']=='carry']
    starts = check.earlier.startup(rows+previous)
    for role in ROLES:
        history = [r for r in rows if r['role']==role]
        for a,b in zip(history,previous,strict=True):
            assert all(a[k]==b[k] for k in ('seed','sign','angle','mode','level','offer','warm'))
            cond = run.condition(role,g,starts['response'])
            for t in a['trace']:
                p = t['readout']
                if p:
                    assert p['rho']==cond['rho']
                    assert len(p['pending'])==(5 if role=='bank' else 2)
        for u,v in zip(history[0]['trace'],previous[0]['trace'],strict=True):
            assert u['obs']==v['obs'] and u['encoder']==v['encoder']
            if u['issued']!=v['issued']:
                break
    return records,updates,starts,process_time()-start


def grade(groups,traces,waits,holds):
    base.match(groups,traces,ALL)
    d = base.contrast(groups,waits,holds,ALL)
    d['all'] = {k:cross.describe(v) for k,v in groups.items()}
    d['cells'] = {k:[cross.describe([r for r in v if r['group']==g]) for g in range(4)]
                  for k,v in groups.items()}
    d['differences'] = {}
    for k,v in d['checks'].items():
        first,control = groups['local'],groups[k]
        change = full.compare(first,control,full.strongest(first+control))
        d['differences'][k] = change
        v['preparation'] = len(d['prep']['local']['flags'])<=len(d['prep'][k]['flags'])
        v['retain'] = not any(r['pair']<0 and r['group']>=2 for r in change['records'])
        motion = d['motion'][k]['issued']
        v['issued'] = motion['local']['jerk']<=1.1*motion[k]['jerk']
    d['passed'] = all(all(bool(q) if f!='new_misses' else not q for f,q in v.items()) for v in d['checks'].values())
    return d


def main():
    begin = process_time()
    old = prior.ROOT/'results.json'
    earlier = json.loads(old.read_text())
    files = {Path(__file__),ROOT/'PROTOCOL.md',old,Path(run.__file__).with_suffix('.cjs'),
             *[run.path(i) for i in range(4)],*map(Path,earlier['pins'])}
    files.update(Path(m.__file__) for m in (run,check,cross,run.trained,run.trained.fit))
    groups,waits = ({k:[] for k in ALL} for _ in range(2))
    for name,target in [('groups',groups),('waits',waits)]:
        target['carry'] = earlier[name]['carry']
    traces,holds,updates,starts,cpu = {},[],[],[],0.
    holds.extend(r for r in earlier['holds'] if r['role']=='carry')
    with ProcessPoolExecutor(4) as pool:
        for g,(records,counts,initial,elapsed) in enumerate(pool.map(verify,range(4))):
            cpu += elapsed
            assert initial==earlier['starts'][g]
            starts.append(initial)
            updates.append(counts)
            for k,m,h in records:
                (groups if h is not None else waits)[k].append(m)
                if h is not None:
                    holds.append(h)
            for p in (run.path(g),prior.path(g)):
                traces.update({(r['role'],r['seed']):r for r in sim.play.read(p) if r['role'] in ALL})
            print('Replayed',g,flush=True)
    assert all(len(groups[k])==32 and len(waits[k])==4 for k in ALL)
    result = grade(groups,traces,waits,holds)
    result.update(updates=updates,starts=starts)
    base.save(ROOT,files,result,groups,waits,holds,cpu+process_time()-begin)
    print(result['checks'],result['cpu'])
    for k,v in result['all'].items():
        print(k,v['pair'],v['triple'],v['all_active'],v['misses'],
              [(r['pair'],r['all_active'],round(r['contacts'][2]['speed'])) for r in result['cells'][k]])


if __name__=='__main__':
    main()
