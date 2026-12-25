"""CL1006. Reconstruct calibration, causal updates and matched movements."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
from time import process_time

import numpy as np

from . import camera_carry as run, recurrence_play_score as prior
from .camera_carry import ROOT,ROLES,play,start,SCHEDULE
from .recurrence_play_score import retrieval,replay,load,score,full,sim,paired


def forecast(history,r,model):
    first = history[0] if history else r
    before = first['x']
    base = first['estimate'] if history else start.infer(before['views'],before['q'],'learn')['estimate']
    def wrist(t):
        return dict(t,x=t['x']['wrist'])
    if r['role'] in ('nearest','recent'):
        pred = retrieval.predict(list(map(wrist,history)),wrist(r),model)
        if pred['source'] is not None:
            return dict(pred,method='flight')
    if r['role']!='fixed' and before['wrist'] and r['x']['wrist']:
        d = np.subtract(r['x']['wrist'],before['wrist'])
        def energy(k):
            p = np.array(model[k]['precision'])
            return float(d@p@d)-np.linalg.slogdet(p)[1]
        if energy('local')<=energy('other'):
            return dict(estimate=base+float(d@model['slope']),method='relative',source=None)
    return dict(estimate=base,method='fixed',source=None)


def event(seq,j):
    if not j:
        return 'cold'
    a,b = seq[j-1:j+1]
    if a==b:
        return 'repeat'
    grip,lens = (a in 'BC')!=(b in 'BC'),(a in 'CD')!=(b in 'CD')
    assert grip!=lens
    return 'grip' if grip else 'wrist'


def verify(g):
    begin = process_time()
    with run.study():
        records,_ = replay.verify(g,ROLES,forecast)
    for (k,m,h),r in zip(records,sim.play.read(run.path(g)),strict=True):
        assert (k,m['seed'])==(r['role'],r['seed'])
        j = r['offer']
        if not j:
            _,stops = run.calibration()
            np.testing.assert_allclose(r['x']['q'],np.rint(np.array([r['warm'][i-1]['measured'] for i in stops])
                                                          /start.fit.STEP)*start.fit.STEP,atol=1e-10)
        else:
            assert not r['warm'] and r['x']['views'] is None and not r['x']['q']
        m['visible'] = r['x']['wrist'] is not None
        if h is not None:
            m['event'] = event(SCHEDULE[g],j)
            m['category'] = prior.category(SCHEDULE[g],j)
        else:
            assert j==10
    return records,process_time()-begin


def match(groups,traces,roles):
    for k in roles:
        for m in groups[k]:
            m['windows'] = {}
    for u in roles[1:]:
        for a,b in zip(groups[roles[0]],groups[u],strict=True):
            assert a['seed']==b['seed']
            if not a['offer']:
                continue
            blocks = [paired.extract(traces[m['role'],m['seed']]) for m in (a,b)]
            n = min(map(len,blocks))
            if n:
                assert n>=5
                for r,block in zip((a,b),blocks,strict=True):
                    r['windows'][u] = {f:paired.measure(block[:n],f) for f in ('measured','issued')}


def by_event(rows):
    part = {}
    for e in ('grip','wrist','repeat','back','grip_next','wrist_next','after_failed_repeat'):
        selected = []
        for i,r in enumerate(rows):
            if not r['offer']:
                continue
            last = rows[i-1]
            use = e==r['event']
            if e=='back':
                use = r['offer']>=8
            if e.endswith('_next'):
                use = r['event']=='repeat' and last['event']==e.split('_')[0]
            if e=='after_failed_repeat':
                use = r['event']=='repeat' and not full.counts(last)['pair']
            if use:
                selected.append(r)
        if selected:
            part[e] = dict(full.summary(selected),tilt=mean(abs(r['recovery']['blade']['tilt']) for r in selected),
                           absolute_error=mean(abs(r['estimate']-r['angle']) for r in selected))
    return part


def contrast(groups,waits,holds,roles):
    primary = roles[0]
    assert set(groups)==set(waits)==set(roles)

    parts = {}
    for c in ('cold','later','repeat','return','new'):
        def select(r):
            return r['offer']>0 if c=='later' else r['category']==c
        rows = {k:list(filter(select,v)) for k,v in groups.items()}
        scores = {k:dict(full.summary(v),tilt=mean(abs(r['recovery']['blade']['tilt']) for r in v),
                         feedback=sum(r['feedback'] for r in v)) for k,v in rows.items()}
        changes = {u:full.compare(rows[primary],rows[u],full.strongest(rows[primary]+rows[u]))
                   for u in roles[1:]}
        parts[c] = dict(scores=scores,changes=changes)
    prep = {}
    for k,v in groups.items():
        all_rows = v+waits[k]
        prep[k] = dict(flags=[r['seed'] for r in all_rows if r['recovery']['blade']['flag']],
                       peak=max(r['recovery']['blade']['path'] for r in all_rows),
                       early=[r['seed'] for r in v if r['write'] is not None and r['write']<0],
                       held=[r['seed'] for r in waits[k] if r['allowed'] or r['wrote']])
    checks,motion = {},{}
    for u,d in parts['later']['changes'].items():
        keys = (primary,u)
        motion[u] = {f:{k:paired.totals([r['windows'][u][f] for r in groups[k] if u in r['windows']])
                        for k in keys} for f in ('measured','issued')}
        a,b = motion[u]['measured'].values()
        assert a['seconds']==b['seconds']
        misses = [r['seed'] for r,s in zip(groups[primary],groups[u],strict=True)
                  if r['gate'] is None and s['gate'] is not None]
        checks[u] = dict(pairs=d['pair']['net']>=3,omit=d['pair']['drop_best_group']>0,
                         fourth=d['triple']['net']>=0,hits=d['active']['drop_best']>0,
                         motion=all(a[f]<=1.1*b[f] for f in ('fast','jerk','turns')),
                         permission=not misses and all(not prep[k][f] for k in keys for f in ('early','held')),
                         new_misses=misses)
    return dict(parts=parts,checks=checks,motion=motion,prep=prep,
                settle=score.audit.comparison.paired_holds(holds,groups))


def grade(groups,waits,holds):
    result = contrast(groups,waits,holds,ROLES)
    result['events'] = {k:by_event(v) for k,v in groups.items()}
    result['sources'] = {k:dict(Counter(r['cue']['method'] for r in v if r['offer'])) for k,v in groups.items()}
    return result


def save(root,files,result,groups,waits,holds,cpu):
    result.update(groups=groups,waits=waits,holds=holds,cpu=cpu,
                  pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (root/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')


def main():
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',*[run.path(g) for g in range(4)],
             *[Path(m.__file__) for m in (run,run.measured,start,play,prior,retrieval,replay,score,full,paired)]}
    for parent in (start,prior):
        old = load(parent.ROOT/'results.json',files)
        files.update(map(Path,old['pins']))
    groups,waits = ({k:[] for k in ROLES} for _ in range(2))
    holds,cpu = [],0.
    with ProcessPoolExecutor(4) as pool:
        for records,elapsed in pool.map(verify,range(4)):
            cpu += elapsed
            for k,m,h in records:
                if h is None:
                    waits[k].append(m)
                else:
                    groups[k].append(m)
                    holds.append(h)
    assert all(len(v)==40 for v in groups.values()) and all(len(v)==4 for v in waits.values())
    traces = {(r['role'],r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))}
    match(groups,traces,ROLES)
    result = grade(groups,waits,holds)
    save(ROOT,files,result,groups,waits,holds,cpu+process_time()-begin)
    print(result['checks'],result['sources'],result['cpu'])
    for name,v in result['parts'].items():
        print(name,[(k,r['n'],r['pair'],r['triple'],r['all_active'],r['misses'],round(r['tilt'],2))
                    for k,r in v['scores'].items()])


if __name__=='__main__':
    main()
