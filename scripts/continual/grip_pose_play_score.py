"""CL1186. Independently reconstruct measured-pitch attribution by sample index."""
from concurrent.futures import ProcessPoolExecutor
import json
from math import floor
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import grip_pose_play as run, mixed_install_score as study, pose_attribution_score as tests
from .grip_pose_play import ROOT,ROLES
from .mixed_install_score import span,prior,panel,sim,base


def pitch(r):
    trace = r['trace']
    times = [t['effect']['request']['time'] for t in trace
             if not t['effect']['n'] and t['effect']['request']]
    if times:
        offset = (times[-1]-.5)*30-trace[0]['i']
        if 0<=offset<=len(trace)-1:
            i = floor(offset)
            left,right = trace[i],trace[min(i+1,len(trace)-1)]
            assert left['i']==trace[0]['i']+i
            return sum(left['encoder'])*(1-offset+i)+sum(right['encoder'])*(offset-i)
    return None


def forecast(history,r,model):
    adjusted = []
    for h in history:
        lesson = h['lesson']
        p = pitch(h)
        if p is not None and lesson['adjusted'] is not None:
            delta = p-sum(h['prefix']['origin'])
            lesson = dict(lesson,adjusted=lesson['adjusted']+(-delta if r['role']=='measured' else delta))
        adjusted.append(dict(h,lesson=lesson))
    return panel.continuous.base.forecast(adjusted,dict(r,role='nearest'),model)


def verify(g):
    start = process_time()
    with (patch.object(panel,'forecast',forecast),
          patch.object(run.panel.camera_carry.start,'infer',run.panel.extended.infer)):
        result = prior.replay(g,run,ROLES,span.check)
    ref = [r for r in sim.play.read(run.panel.path(g)) if r['role']=='full']
    raw = sim.play.read(run.path(g))
    for k in ROLES:
        rows = [r for r in raw if r['role']==k]
        assert all(rows[0][f]==ref[0][f] for f in ('prefix','x','trace','detections','warm','contacts'))
        for r,s in zip(rows,ref,strict=True):
            assert all(r[f]==s[f] for f in ('seed','angle','mode','offer','level','sign','warm'))
            p = pitch(r)
            assert (p is None)==(r['observed_pitch'] is None)
            if p is not None:
                assert abs(p-r['observed_pitch'])<1.e-8
            assert max(map(abs,r['prefix']['origin']))<=18*span.STEP
    return (*result,process_time()-start)


def main():
    start = process_time()
    source = run.panel.ROOT/'results.json'
    archive = json.loads(source.read_text())
    test = tests.ROOT/'results.json'
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md',source,test,
             *map(Path,archive['pins']),*map(Path,json.loads(test.read_text())['pins']),
             *[run.path(g) for g in range(4)]}
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = panel.panel.collect(pool.map(verify,range(4)),ROLES)
    controls = ('full','anchor','startup')
    for k in controls:
        groups[k],waits[k] = archive['groups'][k],archive['waits'][k]
    holds.extend(r for r in archive['holds'] if r['role'] in controls)
    traces = {(r['role'],r['seed']):r for mod,keys in ((run,ROLES),(run.panel,controls))
              for g in range(4) for r in sim.play.read(mod.path(g)) if r['role'] in keys}
    scores = study.summarize(groups,waits,traces)
    contrasts = study.compare('measured',groups,waits,traces,scores)
    for k,c in contrasts.items():
        c['checks']['grip'] = scores['measured']['summary']['error']<scores[k]['summary']['error']
    passed = {k:all(c['checks'].values()) for k,c in contrasts.items()}
    d.update(statistics=scores,contrasts=contrasts,passed=passed)
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['first']['second'],s['all'])
    print(passed,d['cpu'])


if __name__=='__main__':
    main()
