"""Retrospective timing check on TT1570 with a fixed partial camera record."""
from pathlib import Path
from statistics import mean

import numpy as np

from . import tt1571_impact_speed as R
from .tt4_transfer_trial import _read, _write, _hash

M = R.M
CUT = 25


def forecast(history, eye, phase, coef):
    """At tick 25, assume the current face depth until a crossing."""
    assert len(history)==CUT+1
    arm = M.T.C.A.Arm()
    home, face = arm.pose(np.array([history[0]['q'],history[-1]['q']]))
    lateral = [r['wrist'][0] for r in history if r['wrist'] and abs(r['wrist'][0])<.05]
    x = np.median(lateral) if lateral else home[0]
    samples = []
    for j,r in enumerate(history):
        if r['ray'] is not None:
            ray = np.array(r['ray'])
            samples.append((j,eye[1]+(x-eye[0])*ray[1]/ray[0]))
    assert len(samples)>=4
    rate, offset = np.polyfit(*np.array(samples[-7:]).T,1)
    assert rate<0
    t = (face[1]+.026-offset)/rate
    return dict(tick=float(t), wrist=len(lateral), predictions={
        k:v.tolist() for k,v in R.predict(t,phase,coef).items()})


def analyze():
    out = R.analyze()
    assert out==_read(M.ROOT/'summary.json')
    rows = []
    for i,r in enumerate(out['rows']):
        if r['job']['role']!='test':
            continue
        z = _read(M.ROOT/f'trial-{i}.json.gz')
        pred = forecast(z['history'][:CUT+1],z['eye'],r['job']['phase'],out['coefficients'])
        t = z['physical']['onset_tick']
        assert t > CUT
        actual = np.array(r['native'])
        error = {k:float(np.linalg.norm(actual-v)) for k,v in pred['predictions'].items()}
        rows.append(dict(index=i,lead_ms=(t-CUT)*1000/60, timing_ms=(pred['tick']-t)*1000/60,
                         error=error, **pred))

    def summary(group):
        return {k:mean(r['error'][k] for r in group) for k in group[0]['error']}
    return dict(rows=rows, average_mps=summary(rows), groups={
        str(i):summary([r for r in rows if out['rows'][r['index']]['job']['index']==i])
        for i in (5,9)}, code=_hash(Path(__file__)), source=_hash(M.ROOT/'summary.json'))


if __name__=='__main__':
    out = analyze()
    _write(M.ROOT/'early.json',out)
    print(out['average_mps'],out['groups'])
