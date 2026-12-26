"""CL1132. Rebuild all passive lessons, decisions and later joint trajectories."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from statistics import mean
from time import process_time
from unittest.mock import patch

from . import quiet_rebound_play as run,changed_ball_score as baseline
from .quiet_rebound_play import ROOT,ROLES,model,old,arc_axis
from .changed_ball_score import sim,matched,base,stats,parent


def inactive(r):
    return not any(t['started'] or t['obs']['allowed'] for t in r['trace'])


def passive(r):
    if not inactive(r):
        return None
    return model.estimate(r['detections'],[t['issued'] for t in r['trace']],r['prefix']['origin'],arc_axis.prior())


def review(rows):
    denied,held,events = [],[],[]
    pending = []
    for r in rows:
        if inactive(r):
            receipt = passive(r)
            z = dict(seed=r['seed'],receipt=receipt,level=r['level'])
            if r['level'] is None:
                held.append(z)
            else:
                denied.append(z)
                if receipt:
                    pending.append(r['seed'])
        elif pending:
            events.append(dict(previous=pending,seed=r['seed']))
            pending = []
    return denied,held,events


def coverage(files):
    reports = {}
    for n in (1094,1096,1124,1128):
        folder = next(ROOT.parent.glob(f'cl{n}_*'))
        if n==1124:
            folder /= 'old'
        missed,held,follow = [],[],[]
        for i in range(4):
            p = folder/f'part-{i}.json.gz'
            files.add(p)
            k = 'recall' if n==1128 else 'carry'
            history = [r for r in sim.play.read(p) if r['role']==k]
            a,b,c = review(history)
            missed.extend(a)
            held.extend(b)
            follow.extend(c)
        errors = [abs(r['level']-r['receipt']['ratio']) for r in missed if r['receipt']]
        reports[str(n)] = dict(missed=missed,held=held,follow=follow,n=len(errors),
                               mae=mean(errors) if errors else None,held_receipts=sum(bool(r['receipt']) for r in held))
    return reports


def verify(g):
    reference = [r for r in sim.play.read(old.path(g)) if r['role']=='recall']
    def audit(history,index,role):
        v = [old.old.restore(old.SOURCES[g],'local')]
        receipts,changed = {},False
        for r,ref in zip(history,reference,strict=True):
            assert r['seed']==ref['seed'] and r['level']==ref['level']
            if not changed:
                assert r['trace']==ref['trace']
            with patch.object(baseline,'run',old):
                ratio = baseline.replay_prior(v,'recall')
            assert abs(ratio-r['optical_prior'])<1.e-12
            cue = next((t['opening'] for t in r['trace'] if t['opening']),None)
            if cue:
                assert abs(cue['ratio']-ratio)<1.e-12
            waiting = passive(r)
            lesson = old.old.lesson(r['trace'])
            if inactive(r):
                assert lesson is None and not cue
            if waiting:
                changed = True
                lesson = waiting['ratio']
            receipts[r['seed']] = dict(parent.timing(r),ratio=ratio,lesson=lesson,passive=waiting)
            if lesson is not None:
                v.append(lesson)
        return receipts
    with patch.multiple(baseline,run=run,ROLES=ROLES,audit=audit):
        return baseline.verify(g)


def main():
    start = process_time()
    earlier = old.ROOT/'results.json'
    record = json.loads(earlier.read_text())
    files = {Path(__file__),Path(run.__file__),Path(model.__file__),Path(arc_axis.__file__),ROOT/'PROTOCOL.md',
             earlier,*map(Path,record['pins']),*map(Path,json.loads((arc_axis.fit.ROOT/'results.json').read_text())['pins']),
             *[run.path(g) for g in range(4)]}
    comparators = ('recall','shared')
    groups,waits = ({key:[],**{k:record[field][k] for k in comparators}}
                    for field,key in [('groups','observe'),('waits','observe')])
    holds = [h for h in record['holds'] if h['role'] in comparators]
    traces,updates,cpu = {},[],0.
    with ProcessPoolExecutor(4) as pool:
        for g,(records,writes,elapsed) in enumerate(pool.map(verify,range(4))):
            for k,r,h in records:
                if h is None:
                    assert not r['receipt']['passive']
                    waits[k].append(r)
                else:
                    groups[k].append(r)
                    holds.append(dict(h,role=k))
            for module in (old,run):
                traces.update({(r['role'],r['seed']):r for r in sim.play.read(module.path(g))
                               if r['role'] in groups})
            updates.append(writes)
            cpu += elapsed
            print('Verified',g,flush=True)
    survey = coverage(files)
    next_seeds = [e['seed'] for e in survey['1128']['follow']]
    scores = {k:dict(stats(v,waits[k]),following=baseline.summary([r for r in v if r['seed'] in next_seeds]))
              for k,v in groups.items()}
    contrasts = {k:matched.contrast('observe',k,groups,traces,waits) for k in comparators}
    c = contrasts['recall']
    motion = c['motion']
    checks = dict(gain=c['changes']['pair']['net']>0 and c['changes']['active']['drop_best_group']>0,
                  shared=contrasts['shared']['changes']['active']['net']>0,
                  retained=not any(c['changes'][f]['losses'] for f in ('second','pair')),
                  starts=not c['new_misses'],held=not any(v['held_receipts'] for v in survey.values()),
                  settled=set(scores['observe']['sustained'])<=set(scores['recall']['sustained']),
                  smooth=all(motion['observe'][f]<=1.1*motion['recall'][f] for f in ('jerk','fast')))
    d = dict(statistics=scores,updates=updates,survey=survey,contrasts=contrasts,
             checks=checks,passed=all(checks.values()))
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['all'])
    print(checks,d['cpu'])


if __name__=='__main__':
    main()
