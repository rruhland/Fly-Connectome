"""CL1128. Reconstruct memory, motion and decisions across a ball exchange."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from . import changed_ball as run, optical_recall_kernel as kernel
from .changed_ball import ROOT,ROLES,old
from .restart_law_score import continuous,quiet,matched,base,full,stats,parent,flight,sim,summary


def replay_prior(v,role):
    x = np.asarray(v)
    if role=='recall':
        w = np.exp(-np.square((x-x[-1])/(2*run.NOISE)))
        return float(w@x/w.sum())
    return dict(mean=mean(v),latest=v[-1],shared=v[0])[role]


def audit(history,g,role):
    source = run.SOURCES[g]
    key = 'population' if role=='shared' else 'local'
    v = [old.restore(source,key)]
    lessons,receipts = [],{}
    for j,sample in enumerate(history):
        ratio = replay_prior(v,role)
        np.testing.assert_allclose(sample['optical_prior'],ratio,rtol=0,atol=1e-12)
        lesson = old.lesson(sample['trace'])
        t = next((t for t in sample['trace'] if t['opening']),None)
        if t:
            p = t['effect']['request']
            rise = -ratio*p['incoming']
            np.testing.assert_allclose([t['opening'][k] for k in ('ratio','rise','time')],
                     [ratio,rise,p['time']+2*rise/parent.physical.G],rtol=0,atol=1e-10)
        else:
            assert lesson is None and all(u['issued']==sample['prefix']['origin'] for u in sample['trace'])
        begin = 5 if j>=5 else 1
        current = [x for x in lessons[begin:] if x is not None]
        # Remove all earlier receipts at the evaluator's switch, scoring only
        # where a new measurement is already available on this same history.
        receipts[sample['seed']] = dict(parent.timing(sample),ratio=ratio,lesson=lesson,n=len(current),
            stripped=replay_prior(current,'recall') if current else None,
            first_after=bool(current and len(current)==1 and lessons[-1] is not None))
        lessons.append(lesson)
        if lesson is not None:
            v.append(lesson)
    return receipts


def verify(g):
    start = process_time()
    adapter = SimpleNamespace(path=run.path,source=run.desk.source,setup=lambda:run.setup(g))
    blade = quiet.audit.blade
    def capture(world):
        return dict(blade(world),windows=quiet.windows(world))
    with (patch.multiple(continuous,run=adapter,ROLES=ROLES),
          patch.object(flight,'inputs',parent.inputs),patch.object(quiet.audit,'blade',capture)):
        records,writes,_ = continuous.verify(g)
    rows = sim.play.read(run.path(g))
    receipts = {}
    for k in ROLES:
        history = [r for r in rows if r['role']==k]
        if k!='shared':
            assert history[0]['trace']==rows[0]['trace']
        receipts[k] = audit(history,g,k)
    for k,r,h in records:
        if h is None:
            assert not (r['allowed'] or r['wrote'])
        j = 8 if h is None else r['offer']
        phase = 'original' if j==0 else 'changed' if j<=4 else 'return' if j<=7 else 'held'
        r.update(role=k,receipt=receipts[k][r['seed']],event=phase,category=phase)
    return records,writes,process_time()-start


def phases(rows):
    parts = {}
    for phase in ('original','changed','return'):
        v = [r for r in rows if r['event']==phase]
        parts[phase] = summary(v)
        if phase=='original':
            continue
        for part,group in [('first',[r for r in v if r['offer'] in (1,5)]),
                           ('after',[r for r in v if r['receipt']['first_after']]),
                           ('known',[r for r in v if r['receipt']['n']])]:
            if group:
                parts[phase+'_'+part] = summary(group)
                if part=='known':
                    parts[phase+'_'+part]['stripped_mae'] = mean(
                        abs(r['receipt']['stripped']-r['level']) for r in group)
    return parts


def compare(groups,waits,traces,scores):
    contrasts = {k:matched.contrast('recall',k,groups,traces,waits) for k in ROLES[1:]}
    c = contrasts['mean']
    motion = c['motion']
    returned = {r['seed'] for r in groups['recall'] if r['event']=='return'}
    checks = dict(gain=all(v['changes'][f]['drop_best_group']>0 for v in contrasts.values()
                           for f in ('pair','active')),
                  retained=all(not returned.intersection(c['changes'][k]['losses']) for k in ('pair','second')),
                  starts=not c['new_misses'],
                  settled=set(scores['recall']['sustained'])<=set(scores['mean']['sustained']),
                  smooth=all(motion['recall'][f]<=1.1*motion['mean'][f] for f in ('fast','jerk')))
    return dict(contrasts=contrasts,checks=checks,passed=all(checks.values()))


def main():
    start = process_time()
    source = old.ROOT/'results.json'
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),Path(kernel.__file__),
             ROOT/'PROTOCOL.md',source,*map(Path,json.loads(source.read_text())['pins']),
             *[run.path(g) for g in range(4)]}
    groups,waits = ({k:[] for k in ROLES} for _ in range(2))
    holds,traces,updates,cpu = [],{},[],0.
    with ProcessPoolExecutor(4) as pool:
        for g,(records,writes,elapsed) in enumerate(pool.map(verify,range(4))):
            for k,r,h in records:
                if h is None:
                    waits[k].append(r)
                else:
                    groups[k].append(r)
                    holds.append(dict(h,role=k))
            traces.update({(r['role'],r['seed']):r for r in sim.play.read(run.path(g))})
            updates.append(writes)
            cpu += elapsed
            print('Verified',g,flush=True)
    scores = {k:dict(stats(v,waits[k]),phases=phases(v)) for k,v in groups.items()}
    d = dict(statistics=scores,updates=updates,**compare(groups,waits,traces,scores))
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['all'])
    print(d['checks'],d['cpu'])


if __name__=='__main__':
    main()
