"""CL1094. Verify memory scope, replay one installation and compare learning curves."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
from time import process_time
from unittest.mock import patch
import numpy as np

from . import one_setup as run,early_request_score as parent
from .early_request_score import base,full,sim,flight,check,timing
from .one_setup import ROOT,ROLES


def law(k,lessons):
    if not lessons or k=='static':
        return .8
    return lessons[0] if k=='once' else mean(lessons)


def inspect(rows):
    histories = {k:[r for r in rows if r['role']==k] for k in ROLES}
    receipts = {}
    for k,history in histories.items():
        lessons = []
        for j,r in enumerate(history):
            assert r['offer']==j
            ratio = law(k,lessons)
            if not lessons:
                assert r['trace']==histories['static'][j]['trace']
            if k=='carry' and len(lessons)<=1:
                assert r['trace']==histories['once'][j]['trace']
            lesson = next((t['effect']['ratio'] for t in r['trace'] if t['effect']['ratio'] is not None),None)
            cue = next((t for t in r['trace'] if t['opening']),None)
            if cue:
                p = cue['effect']['request']
                rise = -ratio*p['incoming']
                np.testing.assert_allclose([cue['opening'][f] for f in ('ratio','rise','time')],
                       [ratio,rise,p['time']+2*rise/parent.physical.G],atol=1.e-10,rtol=0.)
            if j<8:
                receipts[k,r['seed']] = dict(timing(r),ratio=ratio,lesson=lesson,n=len(lessons))
            else:
                assert lesson is None and not cue
            if lesson is not None:
                lessons.append(lesson)
    return receipts


def verify(g):
    start = process_time()
    with patch.multiple(check,run=run,ROLES=ROLES),patch.object(flight,'inputs',parent.inputs):
        records,writes,_ = check.verify(g)
    rows = sim.play.read(run.path(g))
    for k,r,h in records:
        if h is not None:
            r['event'] = r['category'] = 'repeat' if r['offer'] else 'cold'
    return records,writes,parent.earlier.startup(rows),inspect(rows),process_time()-start


def summarize(rows):
    stats = full.summary(rows)
    played = [r['receipt'] for r in rows if 'error_ms' in r['receipt']]
    return dict(stats,covered=len(played),lessons=sum(r['receipt']['lesson'] is not None for r in rows),
                mae=mean(abs(r['error_ms']) for r in played) if played else None)


def compare(a,b,groups,traces,waits):
    arms = (a,b)
    pair = {k:[dict(r) for r in groups[k]] for k in arms}
    base.match(pair,traces,arms)
    later = {k:[r for r in pair[k] if r['offer']] for k in arms}
    one,two = later.values()
    changes = full.compare(one,two,full.strongest(one+two))
    movement = {f:{k:base.paired.totals([r['windows'][b][f] for r in later[k] if b in r['windows']])
                   for k in arms} for f in ('measured','issued')}
    x,y = movement['measured'].values()
    assert x['seconds']==y['seconds']
    new_misses = [r['seed'] for r,s in zip(one,two,strict=True) if r['gate'] is None and s['gate'] is not None]
    def flags(k):
        return [r['seed'] for r in pair[k]+waits[k] if r['recovery']['blade']['flag']]
    checks = dict(play=all(changes[f]['drop_best_group']>0 for f in ('pair','active')),
                  retained=not changes['triple']['losses'],
                  motion=all(x[f]<=1.1*y[f] for f in ('fast','jerk')),
                  starts=not new_misses and not set(flags(a)).difference(flags(b)))
    return dict(changes=changes,motion=movement,new_misses=new_misses,checks=checks,passed=all(checks.values()))


def main():
    begin = process_time()
    old = parent.ROOT/'results.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',old,Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),
             *[run.path(i) for i in range(4)],*map(Path,json.loads(old.read_text())['pins'])}
    groups,waits = ({k:[] for k in ROLES} for _ in range(2))
    starts,updates,traces,cpu,holds = [],[],{},0.,[]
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
            traces.update({(r['role'],r['seed']):r for r in sim.play.read(run.path(g))})
            print('Replayed',g,flush=True)
    stats = {}
    for k,v in groups.items():
        stats[k] = dict(all=summarize(v),first=summarize([r for r in v if not r['offer']]),
                        later=summarize([r for r in v if r['offer']]),
                        cells=[summarize([r for r in v if r['group']==g]) for g in range(4)],
                        flags=[r['seed'] for r in v+waits[k] if r['recovery']['blade']['flag']])
    contrasts = {a+'_'+b:compare(a,b,groups,traces,waits)
                 for a,b in (('carry','once'),('carry','static'),('once','static'))}
    d = dict(starts=starts,updates=updates,statistics=stats,contrasts=contrasts,
             passed=all(contrasts['carry_'+b]['passed'] for b in ('once','static')))
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-begin)
    print(d['cpu'],d['passed'])
    for k,v in stats.items():
        print(k,v['all'],v['later']['mae'])


if __name__=='__main__':
    main()
