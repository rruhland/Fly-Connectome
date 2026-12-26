"""CL1229. Independently replay public inputs, memory, regression and delivery."""
from concurrent.futures import ProcessPoolExecutor
import json
from functools import lru_cache
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from . import movement_field as run,response_return_score as source
from .movement_field import ROOT,ROLES
from .response_return_score import original,linear,paired,panel,last,sim,base,study,matched_compare
from .motion_lessons_score import BANK,point

REF = run.prior.ROOT


@lru_cache
def examples():
    x,y,w = zip(*json.loads(BANK.read_text()))
    return np.array(x),np.array(y),np.array(w)


def increment(x,weighted):
    z,y,w = examples()
    mask = z[:,0]==x[0]
    score = -np.square(z[mask,1:]-x[1:]).sum(axis=1)/(2*.70**2)
    weight = np.exp(score-score.max())
    if weighted:
        weight *= w[mask]
    return np.average(y[mask],axis=0,weights=weight)


def check_scope(rows):
    lessons = []
    for r in rows:
        k = r['role']
        prior = None if not lessons or k=='static' else np.mean(lessons) if k=='pooled' else lessons[-1]
        old = origin = np.asarray(r['prefix']['origin'][1:4])/linear.STEP
        delta = np.zeros(3)
        for t in r['trace']:
            assert 'early' not in (t['readout'] or {})
            x = point(t,old,origin,delta,prior)
            f = t['field']
            assert (x is None)==(f is None)
            now = np.asarray(t['issued'][1:4])/linear.STEP
            if x:
                np.testing.assert_allclose(x,f['x'],atol=1.e-10,rtol=0)
                change = increment(x,k!='unweighted')
                np.testing.assert_allclose(change,f['change'],atol=1.e-9,rtol=0)
                low = np.maximum(np.maximum(-34,origin-34),old-8)
                high = np.minimum(np.minimum(34,origin+34),old+8)
                np.testing.assert_array_equal(now,np.clip(np.floor(old+change+.5),low,high))
            delta,old = now-old,now
        lesson = next((t['effect']['ratio'] for t in r['trace'] if t['effect']['ratio'] is not None),None)
        if lesson is not None:
            lessons.append(lesson)


def verify(g):
    start = process_time()
    with (patch.multiple(original,run=run,ROLES=ROLES),
          patch.multiple(linear,linearize=paired.combined,verify=paired.check)):
        result = original.verify(g)
    rows = sim.play.read(run.path(g))
    ref = [r for r in sim.play.read(REF/run.path(g).name) if r['role']=='carry']
    for k in ROLES:
        history = [r for r in rows if r['role']==k]
        check_scope(history)
        if k in ('static','pooled'):
            assert history[0]['trace']==rows[0]['trace']
        seen = changed = False
        for r,s in zip(history,ref,strict=True):
            assert all(r[f]==s[f] for f in ('seed','level','warm','framing','angle','release_z'))
            if changed:
                continue
            for x,y in zip(r['trace'],s['trace'],strict=True):
                assert x['obs']==y['obs'] and x['encoder']==y['encoder']
                seen |= bool(x['field'])
                if x['issued']!=y['issued']:
                    assert seen
                    changed = True
                    break
    return (*result[:-1],process_time()-start)


def main():
    start = process_time()
    src = REF/'results.json'
    archive = json.loads(src.read_text())
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),
             ROOT/'PROTOCOL.md',src,*map(Path,archive['pins']),*[run.path(g) for g in range(4)]}
    bank = BANK.parent/'results.json'
    files.update({bank,*map(Path,json.loads(bank.read_text())['pins'])})
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = panel.panel.collect(pool.map(verify,range(4)),ROLES)
    groups['carry'],waits['carry'] = archive['groups']['carry'],archive['waits']['carry']
    holds.extend(r for r in archive['holds'] if r['role']=='carry')
    traces = {}
    for g in range(4):
        rows = sim.play.read(run.path(g))+sim.play.read(REF/run.path(g).name)
        traces.update({(r['role'],r['seed']):r for r in rows if r['role'] in groups})
    with patch.object(study.panel.run,'LEVEL',(.66,.76)):
        scores = study.summarize(groups,waits,traces)
    for k,s in scores.items():
        rows = [traces[k,r['seed']] for r in groups[k]]
        s['contacts'] = source.contacts(rows)
        s['phases'] = source.phases(groups[k])
        s['reads'] = sum(bool(t.get('field')) for r in rows for t in r['trace'])
        s['pairs'] = {str(level):[r['seed'] for r in groups[k] if r['level']==level
                                 and r['active'][1:3]==[True,True]] for level in (.66,.76)}
        assert [x['active'] for x in s['contacts'].values()]==[s['all'][j] for j in ('second','pair','triple')]
        print(k,s['all'])
    contrasts = {}
    for a in ROLES:
        v = matched_compare(a,groups,waits,traces,scores)
        for k,c in v.items():
            c['checks']['middle'] = len(scores[a]['pairs']['0.66'])>len(scores[k]['pairs']['0.66'])
            c['common'] = {j:source.common(scores[a]['contacts'][j]['detail'],scores[k]['contacts'][j]['detail'])
                           for j in (2,3,4)}
        contrasts[a] = v
    d.update(statistics=scores,contrasts=contrasts,
             passed={a:{k:all(c['checks'].values()) for k,c in v.items()} for a,v in contrasts.items()})
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    print(d['passed'],d['cpu'])


if __name__=='__main__':
    main()
