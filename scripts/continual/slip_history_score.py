"""CL992. Reconstruct visual memory, simulate commands and compare paired histories."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
from time import process_time

from . import slip_history as run, visual_updates_score as prior
from .slip_history import ROOT,ROLES,base
from .visual_updates_score import full,paired,score,optical_replay
from .flight_lessons_score import load


def predict(rows,edges,k,fallback):
    if k!='erase':
        return prior.predict(rows,edges,k,fallback)
    begin = max((i for i,r in enumerate(rows) if r['lesson']['adjusted'] is not None),default=0)
    cue = prior.predict(rows[begin:],edges[begin:],'filter',fallback)
    if cue['source'] is not None:
        cue['source'] += begin
    return cue


def verify(g):
    start = process_time()
    with run.guard():
        records,_ = optical_replay.verify(g,run,predict)
    rows = iter(base.sim.play.read(run.path(g)))
    results = iter(records)
    for _ in run.offers(g):
        blocks = {k:paired.extract(next(rows)) for k in ROLES}
        for k in ROLES:
            name,r,h = next(results)
            assert name==k
            if h is None:
                continue
            r['windows'] = {}
            for u in ('relay','erase'):
                n = min(len(blocks['filter']),len(blocks[u]))
                if k in ('filter',u) and n:
                    assert n>=5
                    r['windows'][u] = {m:paired.measure(blocks[k][:n],m) for m in ('measured','issued')}
    assert next(rows,None) is None and next(results,None) is None
    return records,process_time()-start


def grade(groups,waits,holds):
    def section(test):
        sub = {k:list(filter(test,v)) for k,v in groups.items()}
        best = full.strongest(sum(sub.values(),[]))
        scores = {k:dict(full.summary(v),tilt=mean(abs(r['realized']) for r in v),
                         missing=sum(r['drift'] is None for r in v),
                         side=sum(r['cue']['method']=='side' for r in v)) for k,v in sub.items()}
        changes = {u:full.compare(sub['filter'],sub[u],best) for u in ('relay','erase')}
        return dict(scores=scores,changes=changes)
    sections = {name:section(lambda r:r['offer'] in offers) for name,offers in dict(
        all=range(20),cold=[0],before=range(6),scene=range(3,6),first=[6,10],
        later=[7,8,9,11,12,13],revisit=[14,17],back=range(14,20)).items()}
    for level in (.74,.83):
        sections[str(level)] = section(lambda r:r['level']==level)
    motion = {u:{m:{k:paired.totals([r['windows'][u][m] for r in groups[k] if u in r['windows']])
                    for k in ('filter',u)} for m in ('measured','issued')} for u in ('relay','erase')}
    unsafe = {k:[r['seed'] for r in v if r['allowed'] or r['wrote']] for k,v in waits.items()}
    early = {k:[r['seed'] for r in v if r['write'] is not None and r['write']<0] for k,v in groups.items()}
    misses = [a['seed'] for a,b in zip(groups['filter'],groups['relay'],strict=True)
              if a['gate'] is None and b['gate'] is not None]
    a,b = (motion['relay']['measured'][k] for k in ('filter','relay'))
    assert a['seconds']==b['seconds']
    new = sections['later']
    diff = new['changes']['relay']
    checks = dict(pairs=diff['pair']['net']>=4,omit=diff['pair']['drop_best_group']>0,
                  fourth=diff['triple']['net']>=0,hits=diff['active']['drop_best']>0,
                  calibration=new['scores']['filter']['tilt']<new['scores']['relay']['tilt'],
                  prior=all(sections[x]['changes']['relay']['pair']['net']>=0 for x in ('before','all')),
                  motion=all(a[m]<=1.1*b[m] for m in ('turns','jerk')),
                  permission=not (misses or any(unsafe.values()) or any(early.values())))
    retention = (sections['revisit']['changes']['erase']['pair']['net']>=2 and
                 sections['back']['changes']['erase']['active']['net']>=0)
    return dict(sections=sections,motion=motion,unsafe=unsafe,early=early,new_misses=misses,
                checks=checks,retention=retention,settle=score.audit.comparison.paired_holds(holds,groups))


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',*[run.path(g) for g in range(4)],
             *[Path(m.__file__) for m in (run,run.previous,run.descent_replay,prior,optical_replay,paired,full,score)]}
    for old in (run.previous,run.descent_replay):
        load(old.ROOT/'results.json',files)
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
    assert all(len(v)==80 for v in groups.values()) and all(len(v)==8 for v in waits.values())
    result = grade(groups,waits,holds)
    result.update(groups=groups,waits=waits,holds=holds,cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['checks'],result['retention'],result['unsafe'],result['new_misses'],result['cpu'])
    for k,v in result['sections'].items():
        print(k,[(r['pair'],r['triple'],r['all_active'],round(r['tilt'],2)) for r in v['scores'].values()])


if __name__=='__main__':
    main()
