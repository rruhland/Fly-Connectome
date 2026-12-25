"""CL1096. Stable drift stress, full replays and joint optical overlap."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from . import drifting_desk as run,one_setup_score as prior,activation_view as view
from .drifting_desk import ROOT,ROLES
from .one_setup_score import base,parent,sim,flight,check,summarize

TOL = dict(view.prior.FEATURES,approach=1.,first_ms=32.,gap=1.)


def distance(a,b):
    if any(q.get(k) is None for k in TOL for q in (a,b)):
        return None
    return max(abs(a[k]-b[k])/s for k,s in TOL.items())


def matches(actual,panel):
    links = {}
    for key,r in actual.items():
        paired = {k:distance(r,v) for k,v in panel.items()}
        links[key] = [k for k,v in paired.items() if v is not None and v<=1+1.e-8]
    return dict(links=links,n=sum(bool(v) for v in links.values()))


def verify(g):
    start = process_time()
    with patch.multiple(check,run=run,ROLES=ROLES),patch.object(flight,'inputs',parent.inputs):
        records,writes,_ = check.verify(g)
    rows = sim.play.read(run.path(g))
    for k,r,h in records:
        if h is not None:
            r['event'] = r['category'] = 'repeat' if r['offer'] else 'cold'
    labels = {}
    for k in ROLES:
        lessons = []
        for r in (r for r in rows if r['role']==k):
            if not lessons:
                assert r['trace']==next(s['trace'] for s in rows if s['role']=='static' and s['offer']==r['offer'])
            ratio = prior.law(k,lessons)
            t = next((t for t in r['trace'] if t['opening']),None)
            if t:
                p = t['effect']['request']
                rise = -ratio*p['incoming']
                np.testing.assert_allclose([t['opening'][f] for f in ('ratio','rise','time')],
                   [ratio,rise,p['time']+2*rise/parent.physical.G],atol=1.e-10,rtol=0.)
            lesson = next((t['effect']['ratio'] for t in r['trace'] if t['effect']['ratio'] is not None),None)
            labels[k,r['seed']] = dict(prior.timing(r),ratio=ratio,lesson=lesson,n=len(lessons))
            if lesson is not None:
                lessons.append(lesson)
    return records,writes,parent.earlier.startup(rows),labels,process_time()-start


def optical(traces,old):
    actual = old['real']['standard']['rows']
    links = {k:matches(actual,v['standard']['rows']) for k,v in old['sim'].items()}
    current = {}
    for k in ROLES:
        seq = {s:view.lens.sim_marks(r['detections']) for (role,s),r in traces.items()
               if role==k and r['level'] is not None}
        assert len(seq)==32
        panel = view.report(seq)
        new = panel['standard']['rows']
        links[k+'_new'] = matches(actual,new)
        panel['original'] = {i:[s for s,v in new.items() if 'interval_ms' in v and
                               view.prior.distance(r,v)<=1+1.e-8] for i,r in actual.items()}
        current[k] = panel
    def error(v,f):
        return abs(v['standard']['stats'][f]['median']-old['real']['standard']['stats'][f]['median'])
    passed = links['carry_new']['n']>links['early']['n'] and all(
        error(current['carry'],f)<error(old['sim']['early'],f) for f in ('drift_r','gap'))
    return dict(links=links,current=current,passed=passed)


def main():
    begin = process_time()
    old = prior.ROOT/'results.json'
    desk = view.ROOT/'results.json'
    original = json.loads(desk.read_text())
    files = {Path(__file__),ROOT/'PROTOCOL.md',old,desk,Path(run.__file__),Path(prior.__file__),
             *[run.path(i) for i in range(4)],*map(Path,json.loads(old.read_text())['pins']),
             *map(Path,original['pins'])}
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
    contrast = prior.compare(*ROLES,groups,traces,waits)
    d = dict(starts=starts,updates=updates,statistics=stats,contrast=contrast,
             coverage=optical(traces,original),passed=contrast['passed'])
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-begin)
    print(d['cpu'],d['passed'],d['coverage']['passed'])
    for k,v in stats.items():
        print(k,v['all'],v['later']['mae'])


if __name__=='__main__':
    main()
