"""CL1188. Verify unmodified learning, camera coverage and contact energy by height."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import median
from time import process_time
from unittest.mock import patch

from . import release_span as run,grip_pose_play_score as replay,short_energy as energy
from .release_span import ROOT,ROLES
from .grip_pose_play_score import panel,span,prior,sim,base,study


def forecast(history,r,model):
    return replay.forecast(history,dict(r,role='measured'),model)


def verify(g):
    start = process_time()
    with (patch.object(panel,'forecast',forecast),
          patch.object(run.prior.panel.camera_carry.start,'infer',run.prior.panel.extended.infer)):
        result = prior.replay(g,run,ROLES,span.check)
    ref = [r for r in sim.play.read(run.prior.path(g)) if r['role']=='measured']
    raw = sim.play.read(run.path(g))
    for k in ROLES:
        rows = [r for r in raw if r['role']==k]
        assert all(rows[0][f]==ref[0][f] for f in ('prefix','x','warm','idle','cue'))
        for r,s in zip(rows,ref,strict=True):
            assert all(r[f]==s[f] for f in ('seed','angle','mode','offer','level','sign','warm'))
            assert abs(r['release_z']-((232 if (g+r['offer'])%2 else 259)+round(run.SHIFTS[k]*1000))*.001)<1.e-9
            p = replay.pitch(r)
            assert (p is None)==(r['observed_pitch'] is None)
            if p is not None:
                assert abs(p-r['observed_pitch'])<1.e-8
    return (*result,process_time()-start)


def describe(r):
    a = r['contacts'][0]['time'] if r['contacts'] else None
    start = next((t['obs']['now'] for t in r['trace'] if t['started']),None)
    def count(v):
        return dict(n=len(v),side=sum(bool(t['ball'] and t['face']) for t in v),
                    wrist=sum(bool(t['wrist'] and t['wrist']['ball']) for t in v))
    def observed(t):
        return t['gate']['read']
    return dict(energy.evaluate(r),lead=1000*(a-start) if None not in (a,start) else None,
                held=count([t for t in r['detections'] if observed(t)<0]),
                falling=count([t for t in r['detections'] if a is not None and 0<=observed(t)<a]))


def summarize(rows):
    def available(field):
        v = [r[field] for r in rows if r.get(field) is not None]
        return median(v) if v else None
    def count(field):
        return {k:sum(r[field][k] for r in rows) for k in ('n','side','wrist')}
    return dict(n=len(rows),starts=sum(r['started'] for r in rows),
                second=sum('actual' in r for r in rows),active=sum(r.get('active',False) for r in rows),
                held=count('held'),falling=count('falling'),
                **{k:available(k) for k in ('actual','minimum','rise','lead')})


def main():
    start = process_time()
    source = run.prior.ROOT/'results.json'
    archive = json.loads(source.read_text())
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md',source,Path(energy.__file__),
             *map(Path,archive['pins']),*[run.path(g) for g in range(4)]}
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = panel.panel.collect(pool.map(verify,range(4)),ROLES)
    b = 'measured'
    groups[b],waits[b] = archive['groups'][b],archive['waits'][b]
    holds.extend(r for r in archive['holds'] if r['role']==b)
    traces = {(r['role'],r['seed']):r for mod,keys in ((run,ROLES),(run.prior,(b,)))
              for g in range(4) for r in sim.play.read(mod.path(g)) if r['role'] in keys}
    scores = study.summarize(groups,waits,traces)
    for k,v in groups.items():
        rows = [describe(traces[k,r['seed']]) for r in v]
        summary = summarize(rows)
        assert summary['active']==scores[k]['all']['second']
        scores[k]['height'] = dict(rows=rows,overall=summary,
                levels={str(x):summarize([r for r in rows if r['level']==x]) for x in run.prior.panel.LEVEL})
    contrasts = {k:prior.audit.compare(k,b,groups,traces,waits,scores) for k in ROLES}
    passed = {k:all(c['checks'].values()) for k,c in contrasts.items()}
    d.update(statistics=scores,contrasts=contrasts,passed=passed)
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['first']['second'],s['all'])
    print(passed,d['cpu'])


if __name__=='__main__':
    main()
