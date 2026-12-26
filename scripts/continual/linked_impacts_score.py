"""CL1166. Verify two overlapping velocity sensitivities against the issued increments."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
from time import process_time
from unittest.mock import patch

import numpy as np
from . import linked_impacts as run,short_margin_score as panel,first_write_frontier as inverse
from .linked_impacts import ROOT,ROLES
from .short_margin_score import prior,sim,audit,base,coverage,earlier,continuous,control,grip


def combine(linear):
    gravity = -json.loads(Path('artifacts/cl666_motion_frame/results.json').read_text())['symmetric'][0][3]
    def read(prefix,origin,taps,h):
        p,a = linear(prefix,origin,taps,h)
        t = prefix[-1]
        cue = t['opening']
        first = 0.
        if cue and t['effect']['n']==0:
            time = cue['time']-2*cue['rise']/gravity
            first = max(0,(time-.5-t['obs']['now'])*30+.5)
        assert abs(first-t['readout']['first'])<1e-8
        if first>0:
            before,changes = linear(prefix,origin,taps,first)
            p[1:] += cue['ratio']*before[1:]
            a[1:,:changes.shape[1]] += cue['ratio']*changes[1:]
        return p,a
    return read


def verify(g):
    start = process_time()
    verify_old,dense_old = continuous.replay.verify,continuous.dense
    def replay(*args):
        return verify_old(*args,return_check=earlier.check_return)
    def dense(history,arms):
        if history[0]['role']=='initial':
            history = [dict(r,role='startup') for r in history]
        return dense_old(history,arms)
    with (patch.multiple(prior,run=run,ROLES=ROLES),patch.object(continuous,'dense',dense),
          patch.object(continuous.replay,'verify',replay),patch.object(inverse,'linearize',combine(inverse.linearize))):
        records,writes,signals,_ = prior.verify(g)
    rows = sim.play.read(run.path(g))
    reference = sim.play.read(run.panel.path(g))
    checks = {}
    for k,name in zip(ROLES,run.panel.ROLES,strict=True):
        history = [r for r in rows if r['role']==k]
        sources = [r for r in reference if r['role']==name]
        assert bool(sum(writes[k][1:]))==(k=='linked')
        assert history[0]['prefix']==sources[0]['prefix']
        checks[k] = []
        for r,s in zip(history,sources,strict=True):
            assert all(r[f]==s[f] for f in ('seed','angle','offer','warm','sign','mode','level'))
            grip.reference.check_view(r,'blade',[])
            assert r['release_shift']==0.
            i = next((j for j,t in enumerate(r['trace']) if t['readout']),None)
            if not r['offer'] and i is not None:
                assert r['trace'][:i]==s['trace'][:i] and r['trace'][i]['obs']==s['trace'][i]['obs']
            checks[k].append(dict(seed=r['seed'],departures=control.departures(r),
                        first_changed=i is not None and r['trace'][i]['issued']!=s['trace'][i]['issued'],
                        linked=sum(1 for t in r['trace'] if t['readout'] and t['readout']['first']>0)))
    return records,writes,signals,checks,process_time()-start


def main():
    start = process_time()
    source = run.panel.ROOT/'results.json'
    archive = json.loads(source.read_text())
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md',source,Path(run.__file__).with_suffix('.cjs'),
             *map(Path,archive['pins']),*[run.path(g) for g in range(4)]}
    raw = subprocess.check_output(['git','show',coverage.lens.DESK])
    assert sha256(raw).hexdigest()==archive['digest']
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = panel.collect(pool.map(verify,range(4)),ROLES)
    for k in run.panel.ROLES:
        groups[k],waits[k] = archive['groups'][k],archive['waits'][k]
    holds.extend(archive['holds'])
    traces = {(r['role'],r['seed']):r for module in (run,run.panel) for g in range(4)
              for r in sim.play.read(module.path(g))}
    scores = panel.summarize(coverage.physical(raw),groups,waits,traces)
    openings = {}
    for k,v in groups.items():
        a = [traces[k,r['seed']]['contacts'][0]['speed']*1000 for r in v]
        openings[k] = dict(median=median(a),over=sum(x>50 for x in a),under=sum(x<0 for x in a),values=a)
    contrasts = {k:{b:audit.compare(k,b,groups,traces,waits,scores) for b in groups if b!=k}
                 for k in ROLES}
    passed = {k:all(contrasts[k][b]['checks'].values()) for k,b in zip(ROLES,run.panel.ROLES,strict=True)}
    d.update(statistics=scores,contrasts=contrasts,passed=passed,openings=openings)
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['all'])
    print(d['passed'],d['cpu'])


if __name__=='__main__':
    main()
