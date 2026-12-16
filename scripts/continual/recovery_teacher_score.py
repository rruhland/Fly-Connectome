"""Recompute native intervention scores from the saved event streams."""
from pathlib import Path
from collections import Counter
import numpy as np
from . import recovery_teacher as job
from .recovery_teacher import ROOT,ROLES,_read,_write,digest,paths
from . import flight_goals


def score():
    files = {Path(__file__),Path(flight_goals.__file__)}
    sources = {(r['player'],r['launch'],r['leg']):(r,p,t) for r,p,t in job.cases(files)}
    cpu = 0.
    rows = []
    for index in range(4):
        d = paths.load(files,ROOT/f'case-{index}.json.gz')
        cpu += d['cpu']
        for row in d['rows']:
            j = row['leg']
            r,p,t = sources.pop((row['player'],row['launch'],j))
            for role,u in row['trials'].items():
                assert u['start']==(t if role=='early' else r['cue'])
                events = [e for e in p['events'] if e['step']<=u['start']]+u['events']
                assert job.event(events,'contact',1,j)==u['hit']
                assert job.event(events,'legal_return',1,j+1)==u['paid']
                assert u['same']==all(job.event(events,k,-1,j)==job.event(p['events'],k,-1,j)
                                      for k in ('contact','legal_return'))
                assert u['paid'] or events[-1]['kind']=='point'
                if role=='original':
                    assert u['actions']==p['actions'][u['start']:u['start']+len(u['actions'])]
                    assert bool(u['paid'])==r['legal'] and bool(u['hit'])==r['contact']
                else:
                    assert np.max(abs(np.asarray(u['actions'])))<=.8
            rows.append(row['trials'])
    assert not sources and len(rows)==9
    low = [r for r in _read(paths.ROOT/'results.json.gz')['rows'] if r['group']=='low']
    preserve = sum(r['legal'] for r in low if not job.eligible(r))
    scores = {}
    for role in ROLES:
        group = [r[role] for r in rows]
        win = [bool(u['paid']) and u['same'] and not u['blocked'] for u in group]
        old = [bool(r['original']['paid']) for r in rows]
        scores[role] = dict(contacts=sum(bool(u['hit']) for u in group),same=sum(u['same'] for u in group),
            blocked=sum(bool(u['blocked']) for u in group),paid=sum(bool(u['paid']) for u in group),
            saved=sum(x and not y for x,y in zip(win,old)),lost=sum(y and not x for x,y in zip(win,old)),
            clean=sum(win),all_low=preserve+sum(win),
            faults=dict(Counter(u['events'][-1]['reason'] for u in group if not u['paid'])))
    # Inspect the failed impacts using the same gravity-based flight request.
    residuals = []
    for row in rows:
        u = row['early']
        if not u['hit']:
            continue
        sep = next(e for e in u['events'] if e.get('collider')=='learner_racket')
        # The requested lateral half has no effect on the y and z goals.
        residual = np.asarray(sep['velocity'])[1:]-flight_goals.goal(np.array(sep['ball']),1,'gravity')[1:]
        residuals.append([*residual,u['hit']['time']*60-u['at']])
    scores['early']['departure'] = dict(n=len(residuals),both_short=int(np.sum(np.all(
            np.asarray(residuals)[:,:2]<0,axis=1))),median=np.median(residuals,axis=0).tolist())
    early = scores['early']
    return dict(cpu=cpu,scores=scores,passed=early['saved']>=2 and early['saved']>early['lost']
        and early['clean']>scores['cue']['clean'],
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = score()
    print(d['scores'],d['cpu'],d['passed'])
    _write(ROOT/'results.json',d)
