"""CL1083. Check every opening request and preserve paired play comparisons."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from statistics import mean,median
from time import process_time
from unittest.mock import patch
import numpy as np

from . import ball_law as run,paired_rebound as physical
from .ball_law import ROOT,ROLES,panel
from .unbroken_response_score import earlier,sim,base,full
from .correlated_writes_score import check

ALL = (*ROLES,'local')


def validate(rows):
    k = rows[0]['role']
    learned = []
    result = []
    for r in rows:
        trace = r['trace']
        assert r['role']==k and r['offer']==len(result)
        ratio = .57 if k=='constant' else .8
        if learned and k in ('mean','last'):
            ratio = learned[-1] if k=='last' else mean(learned)
        v = next((u for u in trace if u['opening']),None)
        lesson = next((u['effect']['ratio'] for u in trace if u['effect']['ratio'] is not None),None)
        entry = dict(seed=r['seed'],index=r['offer'],ratio=ratio,lesson=lesson,forecast=None)
        if v:
            b = v['opening']
            raw = b.get('original',b)
            initial = v['effect']['request']
            speed = (raw['rise']+.8*initial['incoming'])/1.8
            rise = speed+ratio*(speed-initial['incoming'])
            est = initial['time']+2*rise/physical.G
            valid = rise>.25 and 0<est-raw['at']<14/30
            if valid:
                frame = (np.sqrt(.32*physical.G)-rise)/2
                effort = np.clip(frame+v['effect']['slope']*(-rise-frame),-.45,.45)
                np.testing.assert_allclose([b['rise'],b['time'],b['effort']],[rise,est,effort],atol=1.e-9,rtol=0.)
            else:
                assert b==raw
            entry.update(forecast=b['time'],delta_ms=1000*(b['time']-raw['time']))
            if len(r['contacts'])>=2:
                contact = r['contacts'][1]
                entry.update(error_ms=1000*(b['time']-.5-contact['time']),speed=contact['speed']*1000)
        if lesson is not None:
            assert v and all(t['effect']['ratio']==lesson for t in trace if t['effect']['ratio'] is not None)
            learned.append(lesson)
        result.append(entry)
    return result


def verify(g):
    start = process_time()
    with patch.multiple(check,run=run,ROLES=ROLES):
        records,writes,_ = check.verify(g)
    rows = sim.play.read(run.path(g))
    prior = [r for r in sim.play.read(panel.path(g)) if r['role']=='local']
    starts = earlier.startup(rows+prior)
    lessons = {'local':validate(prior)}
    for k in ROLES:
        history = [r for r in rows if r['role']==k]
        lessons[k] = validate(history)
        for a,b in zip(history,prior,strict=True):
            assert all(a[f]==b[f] for f in ('seed','level','angle','mode','warm','offer','sign'))
        if k!='constant':
            assert all(history[0][f]==prior[0][f] for f in ('trace','detections','contacts','lesson'))
    return records,writes,starts,lessons,process_time()-start


def summarize(groups,lessons):
    out = {}
    for k,v in groups.items():
        parts = {}
        for name,test in (('later',lambda j:j>0),('repeat',lambda j:j%2),('switch',lambda j:j and not j%2),
                          ('short',lambda j:True)):
            selected = [r for r in v if test(r['offer']) and (name!='short' or r['level']<=.53)]
            scored = [lessons[r['group']][k][r['offer']] for r in selected]
            errors = [v for v in scored if 'error_ms' in v]
            parts[name] = dict(full.summary(selected),valid=len(errors),
                mae=mean(abs(v['error_ms']) for v in errors) if errors else None,
                speed=median(v['speed'] for v in errors) if errors else None)
        out[k] = parts
    return out


def screen(d):
    delta = d['parts']['later']['changes']
    a = delta['local']
    checks = d['checks']['local']
    m = d['motion']['local']['measured']
    return dict(second=a['second']['net']>=3 and a['second']['drop_best_group']>0,
                play=not a['pair']['losses'] and a['active']['net']>0,
                permission=checks['permission'],
                prep=len(d['prep']['mean']['flags'])<=len(d['prep']['local']['flags']),
                motion=all(m['mean'][f]<=1.1*m['local'][f] for f in ('fast','jerk')),
                specific=all(delta[k][f]['net']>0 for k in ('last','constant') for f in ('second','active')))


def main():
    begin = process_time()
    old = panel.ROOT/'results.json'
    earlier_data = json.loads(old.read_text())
    files = {Path(__file__),ROOT/'PROTOCOL.md',old,Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),
             Path(physical.__file__),*[run.path(i) for i in range(4)],*map(Path,earlier_data['pins'])}
    groups,waits = ({k:[] for k in ALL} for _ in range(2))
    for key,target in [('groups',groups),('waits',waits)]:
        target['local'] = earlier_data[key]['local']
    traces,updates,starts,lessons,cpu = {},[],[],[],0.
    holds = [r for r in earlier_data['holds'] if r['role']=='local']
    with ProcessPoolExecutor(4) as pool:
        for g,(records,writes,initial,labels,elapsed) in enumerate(pool.map(verify,range(4))):
            cpu += elapsed
            lessons.append(labels)
            starts.append(initial)
            updates.append(writes)
            for k,m,h in records:
                (groups if h is not None else waits)[k].append(m)
                if h is not None:
                    holds.append(h)
            for p in (run.path(g),panel.path(g)):
                traces.update({(r['role'],r['seed']):r for r in sim.play.read(p) if r['role'] in ALL})
            print('Replayed',g,flush=True)
    base.match(groups,traces,ALL)
    d = base.contrast(groups,waits,holds,ALL)
    d.update(updates=updates,starts=starts,lessons=lessons,statistics=summarize(groups,lessons),
             all={k:full.summary(v) for k,v in groups.items()})
    d['screen'] = screen(d)
    d['passed'] = all(d['screen'].values())
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-begin)
    print(d['screen'],d['cpu'])
    for k,r in d['statistics'].items():
        print(k,[(j,v['second'],v['pair'],v['all_active'],v['mae']) for j,v in r.items()])


if __name__=='__main__':
    main()
