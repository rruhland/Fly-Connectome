"""CL989. Check each stored correction, prediction and update from the past only."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
from time import process_time

from . import visual_updates as run, optical_replay, cross_view_score as parent, one_lesson_score as locked
from .visual_updates import ROOT,ROLES,base
from .cross_view_score import full,paired,score,job,sim

COMPARISONS = (('overwrite','relay'),('filter','overwrite'),('filter','chain'))


def predict(rows,edges,k,fallback):
    if k=='chain':
        return parent.reconstruct(rows,edges,k,fallback)
    values = []
    for r in rows:
        label = r['lesson']['adjusted']
        if label is not None:
            label -= sum(r['prefix']['prep'][-1]['issued'])
        values.append(dict(label=label,cue=r['cue']))
    if k=='relay':
        return locked.predict(values,edges,fallback,k)
    for name in ('side','wrist'):
        for i in reversed(range(len(rows))):
            delta = edges[i][name]
            if delta is None:
                continue
            z,c = values[i]['label'],values[i]['cue']
            v = c['variance']
            if z is None:
                if v is None:
                    continue
                x = c['estimate']
            elif v is None or k=='overwrite':
                x,v = z,.45**2
            else:
                # Information-form posterior from the parent prediction and flight.
                a = max(v,(c['estimate']-z)**2-.45**2)
                v = 1/(1/a+1/.45**2)
                x = v*(c['estimate']/a+z/.45**2)
            return dict(source=i,method=name,estimate=x+delta,variance=v+.45**2)
    return dict(source=None,method='fixed',estimate=fallback,variance=None)


def verify(g):
    start = process_time()
    data,_ = optical_replay.verify(g,run,predict)
    rows = iter(sim.play.read(run.path(g)))
    results = iter(data)
    for _ in run.offers(g):
        batch = {k:paired.extract(next(rows)) for k in ROLES}
        for k in ROLES:
            name,r,hold = next(results)
            assert name==k
            r['paired'] = {}
            for a,b in COMPARISONS:
                if k not in (a,b):
                    continue
                n = min(len(batch[a]),len(batch[b]))
                if n:
                    r['paired'][a+'_'+b] = paired.measure(batch[k][:n],'measured')
    assert next(rows,None) is None and next(results,None) is None
    return data,process_time()-start


def grade(groups,waits,holds):
    def section(fn):
        rows = {k:list(filter(fn,v)) for k,v in groups.items()}
        common = full.strongest([r for v in rows.values() for r in v])
        scores = {k:dict(full.summary(v),tilt=mean(abs(r['realized']) for r in v),
                         missing=sum(r['drift'] is None for r in v)) for k,v in rows.items()}
        return dict(scores=scores,changes={a+'_'+b:full.compare(rows[a],rows[b],common) for a,b in COMPARISONS})
    parts = {k:section(lambda r:r['offer'] in indices) for k,indices in
             dict(all=range(11),cold=[0],restore=[5,10]).items()}
    for name,common in [('linked',True),('silent',False)]:
        def match(r):
            return run.overlap(r['group'],int(r['offer']>=6))==common
        parts[name] = section(lambda r:match(r) and r['offer'] in (3,4,8,9))
        parts[name+'_first'] = section(lambda r:match(r) and r['offer'] in (2,7))
    parts.update(weak=section(lambda r:r['level']==.74),strong=section(lambda r:r['level']==.83))
    motion,misses,checks = {},{},{}
    for a,b in COMPARISONS:
        key = a+'_'+b
        motion[key] = {k:paired.totals([r['paired'][key] for r in groups[k] if key in r['paired']]) for k in (a,b)}
        m,n = motion[key].values()
        assert m['seconds']==n['seconds']
        misses[key] = [r['seed'] for r,s in zip(groups[a],groups[b],strict=True)
                       if r['gate'] is None and s['gate'] is not None]
        primary = a=='overwrite'
        d = parts['silent' if primary else 'all']['changes'][key]
        checks[key] = dict(pairs=d['pair']['net']>=(2 if primary else 1),fourth=d['triple']['net']>=0,
                           hits=d['active']['drop_best']>0,
                           permission=not misses[key] and not any(r['write'] is not None and r['write']<0 for r in groups[a])
                           and not any(r['allowed'] or r['wrote'] for r in waits[a]),
                           motion=m['turns']<=1.1*n['turns'] and m['jerk']<=1.1*n['jerk'])
    unsafe = {k:[r['seed'] for r in rows if r['wrote'] or r['allowed']] for k,rows in waits.items()}
    return dict(parts=parts,motion=motion,new_misses=misses,checks=checks,unsafe=unsafe,
                settle=score.audit.comparison.paired_holds(holds,groups))


def main():
    start = process_time()
    old = base.ROOT/'results.json'
    prior = json.loads(old.read_text())
    assert all(score.base.digest(k)==v for k,v in prior['pins'].items())
    # The ordinary collector aborts at an activation during a held descent.
    # Keep it as a failed permission check and retain all other trials for diagnosis.
    groups,waits = ({k:[] for k in ROLES} for _ in range(2))
    holds,cpu = [],0.
    with ProcessPoolExecutor(4) as pool:
        for records,elapsed in pool.map(verify,job.room.ROOMS):
            cpu += elapsed
            for k,m,h in records:
                if h is None:
                    waits[k].append(m)
                else:
                    groups[k].append(m)
                    holds.append(h)
    assert all(len(v)==36 for v in groups.values()) and all(len(v)==8 for v in waits.values())
    result = grade(groups,waits,holds)
    files = {Path(__file__),ROOT/'PROTOCOL.md',old,*[run.path(g) for g in range(4)],
             *[Path(m.__file__) for m in (run,optical_replay,base,parent,locked,run.one_lesson,paired,full,score)]}
    result.update(groups=groups,waits=waits,holds=holds,cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['checks'],result['new_misses'],result['cpu'])
    for k,v in result['parts'].items():
        print(k,[(r['pair'],r['triple'],r['all_active'],round(r['tilt'],2)) for r in v['scores'].values()])


if __name__=='__main__':
    main()
