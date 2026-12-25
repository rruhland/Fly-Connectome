"""CL995. Independent chronological reconstruction of one-flight removal."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
from time import process_time

from . import failure_repeat as run, slip_history_score as previous
from .failure_repeat import ROOT,ROLES,base,parent
from .slip_history_score import score,paired,full,load,optical_replay


def verify(g):
    start = process_time()
    factual = []

    def predict(history,edges,role,fallback):
        nonlocal factual
        if role=='filter':
            factual = list(history)
            past = factual
        else:
            assert len(factual)==len(history)
            past = list(factual)
            if past:
                past[-1] = dict(past[-1],lesson=dict(adjusted=None))
        return previous.predict(past,edges,'filter',fallback)

    with parent.guard():
        records,_ = optical_replay.verify(g,run,predict)
    rows = iter(base.sim.play.read(run.path(g)))
    results = iter(records)
    for _ in run.offers(g):
        blocks = [paired.extract(next(rows)) for _ in ROLES]
        n = min(map(len,blocks))
        for k,v in zip(ROLES,blocks,strict=True):
            name,r,h = next(results)
            assert name==k
            if h is not None:
                r['motion_window'] = {m:paired.measure(v[:n],m) for m in ('measured','issued')} if n else None
    assert next(rows,None) is None and next(results,None) is None
    return records,process_time()-start


def grade(groups,waits,holds):
    actual,omit = (groups[k] for k in ROLES)
    assert all([r['offer'] for r in v]==list(range(12))*4 for v in groups.values())
    def summarize(indices):
        if not indices:
            return None
        rows = {k:[v[i] for i in indices] for k,v in groups.items()}
        summary = {k:dict(full.summary(v),tilt=mean(abs(r['realized']) for r in v),
                          no_lesson=sum(r['drift'] is None for r in v)) for k,v in rows.items()}
        return dict(histories=len({actual[i]['group'] for i in indices}),scores=summary,
                    comparison=full.compare(*[rows[k] for k in ROLES],full.strongest(sum(rows.values(),[]))))
    parts = {k:summarize([i for i,r in enumerate(actual) if r['offer'] in ix])
             for k,ix in dict(all=range(12),cold=[0],changed=[2,4,6,8],back=[10],home_repeat=[1,11],
                              next=[3,5,7,9]).items()}
    follow = [i for i,r in enumerate(actual) if r['offer'] in (3,5,7,9)]
    for k,p in dict(zero=lambda n,d:n==0,visible_zero=lambda n,d:n==0 and d is not None,
                    missing=lambda n,d:d is None,one=lambda n,d:n==1,many=lambda n,d:n>=2).items():
        parts[k] = summarize([i for i in follow if p(sum(actual[i-1]['active']),actual[i-1]['drift'])])
    motion = {m:{k:paired.totals([r['motion_window'][m] for r in v if r['motion_window']])
                 for k,v in groups.items()} for m in ('issued','measured')}
    a,b = (motion['measured'][k] for k in ROLES)
    assert a['seconds']==b['seconds']
    misses = [r['seed'] for r,s in zip(actual,omit,strict=True) if r['gate'] is None and s['gate'] is not None]
    unsafe = {k:[r['seed'] for r in v if r['allowed'] or r['wrote']] for k,v in waits.items()}
    early = {k:[r['seed'] for r in v if r['write'] is not None and r['write']<0] for k,v in groups.items()}
    z = parts['zero']
    new = parts['next']['comparison']
    checks = dict(exposure=bool(z and z['histories']>=3 and z['scores']['filter']['n']>=6),
                  zero=bool(z and z['comparison']['pair']['net']>=3 and z['comparison']['pair']['drop_best_group']>0
                            and z['comparison']['active']['drop_best']>0 and z['comparison']['triple']['net']>=0),
                  overall=new['pair']['net']>=0 and new['active']['drop_best']>0,
                  motion=all(a[k]<=1.1*b[k] for k in ('turns','jerk')),
                  permission=not (misses or any(unsafe.values()) or any(early.values())))
    return dict(parts=parts,motion=motion,new_misses=misses,unsafe=unsafe,early=early,checks=checks,
                settle=score.audit.comparison.paired_holds(holds,groups))


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',*[run.path(g) for g in range(4)],
             *[Path(m.__file__) for m in (run,parent,previous,optical_replay,paired,score,full)]}
    load(parent.ROOT/'results.json',files)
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
    assert all(len(v)==48 for v in groups.values()) and all(len(v)==4 for v in waits.values())
    result = grade(groups,waits,holds)
    result.update(groups=groups,waits=waits,holds=holds,cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['checks'],result['new_misses'],result['unsafe'],result['cpu'])
    for k,v in result['parts'].items():
        print(k,v and [(r['n'],r['pair'],r['triple'],r['all_active'],round(r['tilt'],2))
                       for r in v['scores'].values()])


if __name__=='__main__':
    main()
