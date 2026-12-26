"""CL1290. Check causal gap handling and its consequences for the next movement."""
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from . import track_loss_score as base,gap_lessons as run,session_play_score as session
from .track_loss_score import parent,sim

SLOPE = json.loads(run.play.PRIOR.read_text())['slope']


def screen():
    signals = []
    for g in range(4):
        estimator = run.Feedback()
        for r in sim.play.read(run.previous.path(g)):
            if r['role']!='online' or r['offer']==8:
                continue
            active = next((t['obs']['now'] for t in r['trace'] if t['started']),None)
            def mask(t,face):
                return None if active is not None and run.prior_loss.lost(t-active) else face
            marks = [dict(m,face=mask(m['gate']['stamp'],m['face'])) for m in r['detections']]
            for t in r['trace']:
                for f in t['obs']['frames']:
                    f[1] = mask(*f)
            events = estimator.infer(r['trace'],r['prefix']['origin'])
            def target(d):
                return run.play.throw.learn(d,SLOPE)['adjusted']
            assert target(r['detections'])==r['lesson']['adjusted']
            s = {k:target(run.fill(marks,events,key)) for k,key in run.KEYS.items()}
            signals.append(dict(seed=r['seed'],g=g,j=r['offer'],original=target(r['detections']),
                                missing=target(marks),**s))
    report = {}
    for k in ['missing',*run.ROLES]:
        valid = [r for r in signals if r['original'] is not None and r[k] is not None]
        same = [r for r in valid if all(r[m] is not None for m in ['missing',*run.ROLES])]
        report[k] = dict(valid=len(valid),extra=sum(r['original'] is None and r[k] is not None for r in signals),
                         missing=sum(r['original'] is not None and r[k] is None for r in signals),
                         mae=float(np.mean([abs(r[k]-r['original']) for r in valid])),
                         matched=len(same),common=float(np.mean([abs(r[k]-r['original']) for r in same])))
    return dict(rows=signals,stats=report)


def verify(g):
    revised = {}
    for role,key in run.KEYS.items():
        model = run.Feedback()
        for r in sim.play.read(run.path(g)):
            if r['role']!=role:
                continue
            marks = r['detections']
            events = model.infer(r['trace'],r['prefix']['origin'])
            lessons = run.fill(marks,events,key)
            assert run.play.throw.learn(lessons,SLOPE)==r['lesson']
            for a,b in zip(marks,lessons,strict=True):
                assert a==b or (a['face'] is None and a['gate']['verified'] and dict(b,face=None)==a)
            revised[role,r['seed']] = lessons
    original = session.check.check_lesson
    def check(r,slope):
        return original(dict(r,detections=revised[r['role'],r['seed']]),slope)
    with patch.multiple(parent,run=run,ROLES=run.ROLES),patch.object(session.check,'check_lesson',check):
        return parent.verify(g)


def main():
    start = process_time()
    diagnostic = screen()
    files = {Path(__file__),Path(run.source.__file__),Path(run.face_gap.__file__),run.face_gap.PRIOR,
             run.face_gap.PRIOR.parent/'results.json'}
    refs = dict(face=run.prior_loss,online=run.previous)
    base.report(run,verify,files,refs,{k:'face' for k in (*run.ROLES,'face')})
    dest = run.ROOT/'results.json'
    d = json.loads(dest.read_text())
    d.update(screen=diagnostic,driver_cpu=process_time()-start)
    dest.write_text(json.dumps(d,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
