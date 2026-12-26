"""CL1219. Separate carry effects from time to observe a rebound change."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import learned_opening_score as last,response_return as run
from .learned_opening_score import original,linear,sim,panel,base,study,contacts,common,matched_compare,paired
from .response_return import ROOT,ROLES


def verify(slot):
    start = process_time()
    g,stable = slot%4,slot>=4
    folder = ROOT/('stable' if stable else 'switch')
    with (patch.multiple(run,path=lambda g:folder/f'part-{g}.json.gz',setup=partial(run.setup,stable=stable)),patch.multiple(original,run=run,ROLES=ROLES),
          patch.multiple(linear,linearize=paired.combined,verify=paired.check)):
        result = original.verify(g)
        rows = sim.play.read(run.path(g))
    history = {k:[r for r in rows if r['role']==k] for k in ROLES}
    assert history['guided'][0]['trace']==history['carry'][0]['trace']
    for k,v in history.items():
        for j,r in enumerate(v):
            assert r['offer']==j and r['seed']==121901+9*g+j
            assert r['level']==run.level(g,j,stable)
        if k=='guided':
            assert not any('early' in (t['readout'] or {}) for r in v for t in r['trace'])
        else:
            last.replay(v)
    # Up to the first difference in action only the opening request may vary.
    for r,s in zip(history['carry'],history['guided'],strict=True):
        seen = False
        for x,y in zip(r['trace'],s['trace'],strict=True):
            assert x['obs']==y['obs'] and x['encoder']==y['encoder']
            seen |= 'early' in (x['readout'] or {})
            if x['issued']!=y['issued']:
                assert seen and r['offer']>0
                break
        else:
            continue
        break
    return (*result[:-1],process_time()-start)


def visibility(a,b):
    assert a['seed']==b['seed'] and a['level']!=b['level']
    first = a['contacts'][0]['time']
    assert first==b['contacts'][0]['time']
    visible = action = None
    for x,y in zip(a['trace'],b['trace']):
        t = x['obs']['now']
        assert t==y['obs']['now']
        if visible is None:
            assert x['encoder']==y['encoder']
            if x['obs']!=y['obs']:
                assert t>first
                visible = t
        if x['issued']!=y['issued']:
            assert visible is not None
            action = t
            break
    def timing(r):
        lesson = next((x['obs']['now'] for x in r['trace'] if x['effect']['ratio'] is not None),None)
        second = r['contacts'][1]['time'] if len(r['contacts'])>1 else None
        def left(t):
            return (second-t)*1000 if t is not None and second else None
        return dict(level=r['level'],visible_left=left(visible),action_left=left(action),
                    lesson_left=left(lesson),lesson_ms=(lesson-first)*1000 if lesson is not None else None)
    return dict(seed=a['seed'],visible_ms=(visible-first)*1000 if visible is not None else None,
                action_ms=(action-first)*1000 if action is not None else None,switch=timing(a),stable=timing(b))


def phases(rows):
    def summary(v):
        return dict(n=len(v),hits=sum(sum(r['active']) for r in v),
                    first=sum(any(r['active'][:1]) for r in v),
                    **{k:sum(r['active'][1:1+i]==[True]*i for r in v)
                       for i,k in enumerate(('second','pair','triple'),1)})
    return {k:summary([r for r in rows if r['offer'] in ids]) for k,ids in
            dict(cold=[0],repeat=[1],change=[2,5],one=[3,6],two=[4,7],restore=[5,6,7]).items()}


def report(name,results):
    start = process_time()
    folder = ROOT/name
    src = last.ROOT/'results.json'
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),
             ROOT/'PROTOCOL.md',src,*map(Path,json.loads(src.read_text())['pins']),
             *[folder/f'part-{g}.json.gz' for g in range(4)]}
    groups,waits,holds,d,cpu = panel.panel.collect(results,ROLES)
    traces = {(r['role'],r['seed']):r for g in range(4) for r in sim.play.read(folder/f'part-{g}.json.gz')}
    with patch.object(study.panel.run,'LEVEL',(.57,.76)):
        scores = study.summarize(groups,waits,traces)
    for k,s in scores.items():
        rows = [traces[k,r['seed']] for r in groups[k]]
        s['contacts'] = contacts(rows)
        s['phases'] = phases(groups[k])
        s['paired_reads'] = sum('early' in (t['readout'] or {}) for r in rows for t in r['trace'])
        if k!='guided':
            s['memory'] = [v for g in range(4) for v in last.replay(rows[g*8:g*8+8])]
        assert [x['active'] for x in s['contacts'].values()]==[s['all'][j] for j in ('second','pair','triple')]
        print(name,k,s['all'])
    v = matched_compare('carry',groups,waits,traces,scores)
    for k,c in v.items():
        c['common'] = {j:common(scores['carry']['contacts'][j]['detail'],scores[k]['contacts'][j]['detail'])
                       for j in (2,3,4)}
    d.update(statistics=scores,contrasts=dict(carry=v),
             passed={k:all(c['checks'].values()) for k,c in v.items()})
    base.save(folder,files,d,groups,waits,holds,cpu+process_time()-start)
    print(d['passed'],d['cpu'])
    return traces


def main():
    with ProcessPoolExecutor(4) as pool:
        changed = report('switch',pool.map(verify,range(4)))
        fixed = report('stable',pool.map(verify,range(4,8)))
    start = process_time()
    evidence = {k:[] for k in ROLES}
    for key,a in changed.items():
        b = fixed[key]
        if a['offer']<2:
            assert a==b
        if a['offer']==2:
            evidence[a['role']].append(visibility(a,b))
    files = set()
    for name in ('switch','stable'):
        src = ROOT/name/'results.json'
        files.update([src,*map(Path,json.loads(src.read_text())['pins'])])
    base.save(ROOT,files,dict(evidence=evidence),{}, {},[],process_time()-start)


if __name__=='__main__':
    main()
