"""Retrospective timing diagnostic. Keep the stereo trigger and motion model fixed."""
from pathlib import Path
from statistics import mean

import numpy as np

from . import tt1671_early_clock as E
from .tt4_transfer_trial import _read,_hash,_write

ROOT = Path('artifacts/tt1673_clock_inputs')


def compare(z, fit):
    optics,h,phase = E.prefix(z)
    eye = np.array(z['eye'])
    home = E.M.T.C.A.Arm().pose(np.array(h[0]['q']))[0,0]
    # Left-only depth assumes the original blade center plane. Keep exactly
    # the timestamps where stereo was available and the original trigger.
    samples = [(j,r['stereo']) for j,r in enumerate(optics,14) if r['oblique']
               and r['stereo'] is not None][-7:]
    projected = []
    for j,_ in samples:
        ray = np.array(h[j]['ray'])
        point = eye+ray*(home-eye[0])/ray[0]
        projected.append([j,point[1]])
    ticks, y = np.array(projected).T
    t = len(h)-1
    rate, depth = np.polyfit((ticks-t)/60,y,1)
    face = E.M.T.C.A.Arm().pose(np.array(h[-1]['q']))[0,1]
    dt = (face+.026-depth)/rate
    result = dict(fixed=t+dt*60)
    for _ in range(4):
        angle = E.M.OMEGA*(t/60+dt)+phase
        level = np.array([1,np.sin(angle),np.cos(angle)])@np.array(fit['coef'])[:,0]
        dt = (level+.026-depth)/rate
    result['moving'] = t+dt*60
    return result


def analyze():
    base = _read(E.ROOT/'summary.json')
    fit = _read(E.PLAN)['fit']
    rows = []
    for i,row in enumerate(base['rows']):
        source = E.N.ROOT/f'{i}-release.json.gz'
        assert _hash(source)==row['source']
        z = _read(source)
        pred = compare(z,fit)
        onset = z['physical']['onset_tick']
        err = {k:abs(v-onset)*1000/60 for k,v in pred.items()}
        rows.append(dict(source=row['source'],stereo=row['time_ms'],centerline=err))
    avg = {k:{t:mean(r[k][t] for r in rows) for t in ('fixed','moving')}
           for k in ('stereo','centerline')}
    return dict(code=_hash(Path(__file__)),source=_hash(E.ROOT/'summary.json'),rows=rows,mean_ms=avg)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    out = analyze()
    _write(ROOT/'summary.json',out)
    print(out['mean_ms'])
