"""CL1184. Verify each preparation, carried predictor and complete drop separately."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import mixed_install as run,ready_span_score as span
from .mixed_install import ROOT,ROLES
from .ready_span_score import prior,panel,sim,base


def verify(g):
    start = process_time()
    records,writes,signals,checks = [],{},{},{}
    for k in ROLES:
        infer = run.limited if k=='limited' else run.extended.infer
        with patch.object(run.camera_carry.start,'infer',infer):
            a,b,c,d = prior.replay(g,run,(k,),span.check)
        records.extend(a)
        writes.update(b)
        signals.update(c)
        checks.update(d)
    rows = sim.play.read(run.path(g))
    ref = rows[:9]
    x = ref[0]['x']
    expected = run.extended.fit.predict(x['views'],run.extended.fit.poses(x['q']))
    for k in ROLES:
        history = [r for r in rows if r['role']==k]
        a,b = history[0],ref[0]
        assert all(a[f]==b[f] for f in ('warm','idle','x','calibration','wrist_marks'))
        assert abs(expected['original' if k=='limited' else 'extended']-a['estimate'])<1.e-8
        if k=='anchor':
            assert a['trace']==b['trace']
        if k=='startup':
            assert a['prefix']==b['prefix']
            for t,v in zip(a['trace'],b['trace'],strict=True):
                assert t['obs']==v['obs'] and t['encoder']==v['encoder']
                if t['issued']!=v['issued']:
                    assert t['readout']['weights']!=v['readout']['weights']
                    break
        for r,s in zip(history,ref,strict=True):
            assert all(r[f]==s[f] for f in ('seed','offer','angle','level','mode','warm','sign'))
            assert max(map(abs,r['prefix']['origin']))<=18*span.STEP
            assert not any((t['readout'] or {}).get('falling') for t in r['trace'])
    return records,writes,signals,checks,process_time()-start


def summarize(groups,waits,traces):
    scores = panel.summarize(groups,waits,traces)
    for k,v in groups.items():
        rows = [traces[k,r['seed']] for r in v]
        scores[k]['opening'] = prior.opening.impacts(rows)
        scores[k]['alignment'] = dict(all=span.detail(rows),
            cold=span.detail([r for r in rows if not r['offer']]),
            switch=span.detail([r for r in rows if r['offer'] in (3,6)]))
        scores[k]['switches'] = panel.detail([r for r in rows if r['offer'] in (3,6)])
        assert scores[k]['opening']['first']==sum(any(r['active'][:1]) for r in v)
    return scores


def compare(candidate,groups,waits,traces,scores):
    contrasts = {}
    a = scores[candidate]
    for b in groups:
        if b==candidate:
            continue
        c = prior.audit.compare(candidate,b,groups,traces,waits,scores)
        c['new_sustained'] = sorted(set(a['sustained'])-set(scores[b]['sustained']))
        if b in ('limited','wait'):
            c['checks']['tilt'] = a['alignment']['cold']['tilt']<scores[b]['alignment']['cold']['tilt']
        contrasts[b] = c
    return contrasts


def main():
    start = process_time()
    source = run.extended.ROOT/'results.json'
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(run.__file__),source,
             Path(run.__file__).with_suffix('.cjs'),*map(Path,json.loads(source.read_text())['pins']),
             *[run.path(g) for g in range(4)]}
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = panel.panel.collect(pool.map(verify,range(4)),ROLES)
    traces = {(r['role'],r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))}
    scores = summarize(groups,waits,traces)
    contrasts = compare('full',groups,waits,traces,scores)
    passed = {k:all(c['checks'].values()) for k,c in contrasts.items()}
    a = scores['full']
    eligible = all(passed.values()) and a['first']['second']>=3 and not (a['all']['misses'] or a['sustained'])
    d.update(statistics=scores,contrasts=contrasts,passed=passed,eligible=eligible)
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['first']['second'],s['all'])
    print(passed,eligible,d['cpu'])


if __name__=='__main__':
    main()
