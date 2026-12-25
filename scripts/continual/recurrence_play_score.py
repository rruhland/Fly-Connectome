"""CL1001. Reconstruct the motion and evaluate recurrence on irregular schedules."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
from time import process_time

from . import recurrence_play as run, retrieve_view_score as retrieval, session_play_score as replay
from .recurrence_play import ROOT, ROLES, SCHEDULE, play
from .session_play_score import load, score, full, sim, paired


def category(sequence,j):
    if not j:
        return 'cold'
    if sequence[j]==sequence[j-1]:
        return 'repeat'
    return 'return' if sequence[j] in sequence[:j] else 'new'


def forecast(history,r,model):
    predict = replay.predict if r['role']=='relay' else retrieval.predict
    return predict(history,r,model)


def verify(g):
    start = process_time()
    with run.study():
        records,_ = replay.verify(g,ROLES,forecast)
    # CL998 fills only its own five follow-ups. Match every later drop here.
    blocks = {}
    for (k,m,h),r in zip(records,sim.play.read(run.path(g)),strict=True):
        assert (k,m['seed'])==(r['role'],r['seed'])
        if h is None:
            assert r['offer']==len(SCHEDULE[g])
            continue
        j = m['offer']
        m['category'] = category(SCHEDULE[g],j)
        m['windows'] = {}
        blocks[k,j] = paired.extract(r),m
    for j in range(1,len(SCHEDULE[g])):
        for u in ROLES[1:]:
            both = [blocks[k,j] for k in (ROLES[0],u)]
            n = min(len(a) for a,_ in both)
            if n:
                assert n>=5
                for a,m in both:
                    m['windows'][u] = {f:paired.measure(a[:n],f) for f in ('measured','issued')}
    return records,process_time()-start


def grade(groups,waits,holds):
    parts = {}
    for c in ('cold','later','repeat','return','new'):
        def select(r):
            return r['offer']>0 if c=='later' else r['category']==c
        rows = {k:list(filter(select,v)) for k,v in groups.items()}
        scores = {k:dict(full.summary(v),tilt=mean(abs(r['recovery']['blade']['tilt']) for r in v),
                         feedback=sum(r['feedback'] for r in v)) for k,v in rows.items()}
        changes = {u:full.compare(rows['nearest'],rows[u],full.strongest(rows['nearest']+rows[u]))
                   for u in ROLES[1:]}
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
        keys = ('nearest',u)
        motion[u] = {f:{k:paired.totals([r['windows'][u][f] for r in groups[k] if u in r['windows']])
                        for k in keys} for f in ('measured','issued')}
        a,b = motion[u]['measured'].values()
        assert a['seconds']==b['seconds']
        misses = [r['seed'] for r,s in zip(groups['nearest'],groups[u],strict=True)
                  if r['gate'] is None and s['gate'] is not None]
        checks[u] = dict(pairs=d['pair']['net']>=3,omit=d['pair']['drop_best_group']>0,
                         fourth=d['triple']['net']>=0,hits=d['active']['drop_best']>0,
                         motion=all(a[f]<=1.1*b[f] for f in ('fast','jerk','turns')),
                         permission=not misses and all(not prep[k][f] for k in keys for f in ('early','held')),
                         new_misses=misses)
    return dict(parts=parts,checks=checks,motion=motion,prep=prep,
                settle=score.audit.comparison.paired_holds(holds,groups))


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',*[run.path(g) for g in range(4)],
             *[Path(m.__file__) for m in (run,play,run.source,retrieval,replay,paired,score,full)]}
    for parent in (run.source,play):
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
    result = grade(groups,waits,holds)
    result.update(groups=groups,waits=waits,holds=holds,cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['checks'],result['prep'],result['cpu'])
    for name,v in result['parts'].items():
        print(name,[(k,r['n'],r['pair'],r['triple'],r['all_active'],r['misses'],round(r['tilt'],2))
                    for k,r in v['scores'].items()])


if __name__=='__main__':
    main()
