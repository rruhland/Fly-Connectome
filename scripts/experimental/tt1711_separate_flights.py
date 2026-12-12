"""Fit pre- and post-impact arcs using only table RGB estimates and public joint state."""
from pathlib import Path
from statistics import median

import numpy as np

from . import tt1710_departure_view as D, tt37_rebound as F
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1711_separate_flights')
M = D.M


def measure(history,stride):
    view = D.View()
    samples = []
    for j,h in enumerate(history):
        assert view.step(j,h['p'],stride).tolist()==h['u']
        p = h['p']
        if p is not None and p[1]>-.84 and p[2]>.79:
            samples.append([j,*p])
    before = np.array([r for r in samples if r[0]<view.reopen][-7:])
    after = np.array([r for r in samples if r[0]>=view.reopen][:7])
    if min(len(before),len(after))<4:
        return None
    # The passive face is nominally vertical. Read its depth from encoders.
    pose = M.T.C.A.Arm().pose(np.array(history[view.reopen-2]['q']))[0]
    depth = pose[1]+.026
    t = before[-1,0]
    b,v,a = F.fit((before[:,0]-t)/60,before[:,1:])
    if v[1]>=-.5:
        return None
    dt = 0.
    for _ in range(4):
        dt = (depth-b[1]-.5*a[1]*dt**2)/v[1]
    incoming = -(v[1]+a[1]*dt)
    strike = t+60*dt
    out,vel,acc = F.fit((after[:,0]-strike)/60,after[:,1:])
    # Same inferred strike, same incoming speed and same final optical
    # sample. The comparator spans the whole contact and departure.
    span = (after[-1,1+1]-depth)*60/(after[-1,0]-strike)
    if not .3<vel[1]/incoming<1.2:
        return None
    return dict(pre=len(before),post=len(after),clock=strike,approach=incoming,
                departure=vel[1],span=span/incoming,split=vel[1]/incoming)


def estimates():
    meta = _read(D.ROOT/'summary.json')
    assert all(_hash(Path(f))==h for f,h in meta['pins'].items())
    rows = []
    for r in meta['rows']:
        f = Path(r['source'])
        assert _hash(f)==r['digest']
        z = _read(f)
        rows.append(dict(source=str(f),digest=r['digest'],fit=measure(z['history'],z['stride'])))
    accepted = [r['fit'] for r in rows if r['fit']]
    response = {k:median(v[k] for v in accepted) for k in ('split','span')}
    return dict(source=_hash(D.ROOT/'summary.json'),rows=rows,accepted=len(accepted),
                response=response,code=_hash(Path(__file__)),arc=_hash(Path(F.__file__)))


def audit(summary):
    # A separate evaluator compares with normal velocity ratios. These
    # data are never returned to the estimator or loaded by the drop study.
    rows = []
    for r in summary['rows']:
        z = _read(Path(r['source']))
        check = M.T.audit(z['events'])
        assert check['incoming'] and check['clean'] and check['detached']
        if r['fit'] is None:
            continue
        touch = next(e for e in z['events'] if e['kind']=='contact' and e['side']==1)
        exit_event = next(e for e in z['events'] if e.get('collider')=='learner_racket'
                          and e['kind']=='separation')
        ratio = -exit_event['velocity'][1]/touch['incoming'][1]
        rows.append(dict(source=r['digest'],exit_ratio=ratio,
                  duration_ms=1000*(exit_event['time']-touch['time']),
                  errors={k:abs(r['fit'][k]-ratio) for k in ('span','split')}))
    return dict(rows=rows,median=median(r['exit_ratio'] for r in rows),
                median_error={k:median(r['errors'][k] for r in rows) for k in ('span','split')})


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    out = estimates()
    _write(ROOT/'summary.json',out)
    test = audit(out)
    _write(ROOT/'audit.json',test)
    print(out['accepted'],out['response'],test['median'],test['median_error'])
