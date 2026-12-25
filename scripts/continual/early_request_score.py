"""CL1086. Replay each session and check every early request against its prefix."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from statistics import median
from time import process_time
from unittest.mock import patch
import numpy as np

from . import early_request as run,ball_law as normal
from . import first_flight_score as flight
from .early_request import ROOT,ROLES,panel
from .ball_law_score import check,earlier,sim,base,full,physical

ALL = (*ROLES,'mean','local')


def inputs(row):
    """Check CL735 drift and permission, with CL1086's forecast deadline."""
    obs = flight.study.OpticalDrift()
    marks = iter(row['detections'])
    opening = None
    for j,t in enumerate(row['trace']):
        for _ in t['obs']['samples']:
            obs.observe(next(marks))
        assert flight.study.state(obs)==t['obs']['drift']
        obs.read(t)
        p = t['opening']
        if p:
            if not opening:
                assert t['obs']['allowed'] and t['effect']['n']==0
                assert p['index']==round(30*t['effect']['request']['time']) and p['at']==j/30
                assert 0<p['time']-p['at']<14/30 and p['rise']>.25
                opening = p
            assert opening==p
    assert next(marks,None) is None
    return opening


def verify(g):
    start = process_time()
    with patch.multiple(check,run=run,ROLES=ROLES),patch.object(flight,'inputs',inputs):
        records,writes,_ = check.verify(g)
    rows = sim.play.read(run.path(g))
    prior = [r for r in sim.play.read(panel.path(g)) if r['role']=='local']
    starts = earlier.startup(rows+prior)
    histories = {k:[r for r in rows if r['role']==k] for k in ROLES}
    for k,history in histories.items():
        ratios = []
        for a,b in zip(history,prior,strict=True):
            assert all(a[f]==b[f] for f in ('seed','level','angle','mode','warm','offer','sign'))
            law = sum(ratios)/len(ratios) if ratios and k=='early' else .8
            if k=='early' and not ratios:
                assert a['trace']==histories['static'][a['offer']]['trace']
            t = next((t for t in a['trace'] if t['opening']),None)
            if t:
                p = t['effect']['request']
                cue = t['opening']
                rise = -p['incoming']*law
                frame = (np.sqrt(.32*physical.G)-rise)/2
                effort = np.clip(frame+t['effect']['slope']*(-rise-frame),-.45,.45)
                np.testing.assert_allclose([cue[f] for f in ('rise','time','effort','ratio','at')],
                    [rise,p['time']+2*rise/physical.G,effort,law,.5+t['i']/30],atol=1.e-9,rtol=0.)
                assert t['obs']['allowed'] and t['started'] and t['readout']
            lesson = next((t['effect']['ratio'] for t in a['trace'] if t['effect']['ratio'] is not None),None)
            if lesson is not None:
                ratios.append(lesson)
    return records,writes,starts,process_time()-start


def timing(r):
    t = next((t for t in r['trace'] if t['readout']),None)
    d = dict(seed=r['seed'],level=r['level'],index=r['offer'])
    if t:
        d.update(start=t['i'],lead_ms=1000*(r['contacts'][0]['time']-t['i']/30))
    if len(r['contacts'])>=2:
        b = r['contacts'][1]
        d.update(speed=1000*b['speed'],rise=1000*b['rise'])
        if t:
            d.update(error_ms=1000*(t['opening']['time']-.5-b['time']))
    return d


def describe(rows,lookup):
    def describe_subset(v):
        sub = [lookup[r['role'],r['seed']] for r in v]
        def mid(f):
            a = [r[f] for r in sub if f in r]
            return median(a) if a else None
        return dict(full.summary(v),start=mid('start'),lead_ms=mid('lead_ms'),
                    speed=mid('speed'),rise=mid('rise'))
    parts = {str(level):describe_subset([r for r in rows if r['level']==level])
             for level in sorted(set(r['level'] for r in rows))}
    return dict(parts,first=describe_subset([r for r in rows if not r['offer']]),
                later=describe_subset([r for r in rows if r['offer']]),all=describe_subset(rows))


def screen(d):
    delta = d['parts']['later']['changes']
    v = delta['mean']['second']
    result = dict(early=v['net']>=3 and v['drop_best_group']>0,
                  learning=delta['static']['second']['net']>0)
    for k in ('mean','local'):
        m = d['motion'][k]['measured']
        result[k+'_motion'] = all(m['early'][f]<=1.1*m[k][f] for f in ('fast','jerk'))
        result[k+'_play'] = not delta[k]['pair']['losses'] and delta[k]['active']['net']>=0
        result[k+'_start'] = d['checks'][k]['permission'] and len(d['prep']['early']['flags'])<=len(d['prep'][k]['flags'])
    return result


def main():
    begin = process_time()
    old = normal.ROOT/'results.json'
    previous = json.loads(old.read_text())
    files = {Path(__file__),ROOT/'PROTOCOL.md',old,Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),
             *[run.path(i) for i in range(4)],*map(Path,previous['pins'])}
    groups,waits = ({k:[] for k in ALL} for _ in range(2))
    for key,target in [('groups',groups),('waits',waits)]:
        for k in ALL[2:]:
            target[k] = previous[key][k]
    traces,updates,starts,cpu = {},[],[],0.
    holds = [r for r in previous['holds'] if r['role'] in ALL[2:]]
    with ProcessPoolExecutor(4) as pool:
        for g,(records,writes,initial,elapsed) in enumerate(pool.map(verify,range(4))):
            cpu += elapsed
            starts.append(initial)
            updates.append(writes)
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
    d.update(updates=updates,starts=starts,statistics={k:describe(v,info) for k,v in groups.items()},
             timing={k:[info[k,r['seed']] for r in v] for k,v in groups.items()})
    d['screen'] = screen(d)
    d['passed'] = all(d['screen'].values())
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-begin)
    print(d['screen'],d['cpu'])
    for k,r in d['statistics'].items():
        print(k,[(j,v['second'],v['pair'],v['all_active']) for j,v in r.items()])


if __name__=='__main__':
    main()
