"""Forecast blade contact from active vision at the first TT1623 trigger."""
from pathlib import Path
from statistics import mean
import sys

import numpy as np

from . import tt1670_new_approach as N, tt1571_impact_speed as V
from .tt4_transfer_trial import _hash, _read, _write

M, W = N.M, N.W
ROOT = Path('artifacts/tt1671_early_clock')
PLAN = ROOT/'protocol.json'


def prefix(z):
    cue = next(j for j,v in enumerate(z['optics'],14) if W.release(v))
    return z['optics'][:cue-13], z['history'][:cue+1], z['phase']


def learn(packets):
    """Fit blade depth, height and shoulder tracking before roll release."""
    body = M.T.C.A.Arm()
    X,Y = [], []
    for _,h,phase in packets:
        q = np.array([v['q'] for v in h[14:]])
        q[:,4] = M.HOME[4]
        y = body.pose(q)[:,1:3]
        Y.extend(np.column_stack([y,q[:,1]]))
        for j in range(14,len(h)):
            theta = M.OMEGA*j/60+phase
            X.append([1.,np.sin(theta),np.cos(theta)])
    coef = np.linalg.lstsq(X,Y,rcond=None)[0]
    delay = float(np.arctan2(-coef[2,2],coef[1,2])/M.OMEGA)
    return dict(coef=coef.tolist(),delay=delay,samples=len(X))


def train():
    return learn([prefix(_read(W.ROOT/f'{i}.json.gz')) for i in range(16)])


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (N,W,M,V,M.T.C.A,M.J.D.M)]
    files += [N.PLAN,W.PLAN,M.T.C.A.MODEL,W.ROOT/'summary.json',Path(__file__)]
    files += [W.ROOT/f'{i}.json.gz' for i in range(16)]
    pins = {str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}
    _write(PLAN, dict(pins=pins,fit=train(),
        method='Before examining new feed errors. At first TT1623 cue fit '
        'depth against time on at most seven most recent paired sights. '
        'Compare holding current blade depth to a sinusoidal encoder fit '
        'using earlier TT1623 prefixes only. Evaluate time to first '
        'overlap and average norm of velocity error in y,z vs requested '
        'speed at static time, TT1069 lag at static time and command '
        'phase at learned time. Require every trial, >80 ms lead, and '
        'at least 20% lower timing MAE and 10% lower speed error than '
        'the static clock and requested speed. Report controls.'))


def forecast(optics,h,phase,fit):
    t = len(h)-1
    assert len(optics)==t-13 and W.release(optics[-1]) and not any(map(W.release,optics[:-1]))
    samples = [[j,v['stereo'][1]] for j,v in enumerate(optics,14)
               if v['oblique'] and v['stereo'] is not None][-7:]
    assert len(samples)>=4
    ticks, depth = np.array(samples).T
    rate, y = np.polyfit((ticks-t)/60,depth,1)
    assert rate < 0
    body = M.T.C.A.Arm()
    held = body.pose(np.array(h[-1]['q']))[0,1]
    dt = (held+.026-y)/rate
    raw = V.predict(t+dt*60,phase,np.zeros((2,2)))
    coef = np.asarray(fit['coef'])[:,:2]
    # Refine a crossing time, with no action search or simulator access.
    future = dt
    for _ in range(4):
        angle = M.OMEGA*(t/60+future)+phase
        level = np.array([1,np.sin(angle),np.cos(angle)])@coef[:,0]
        future = (level+.026-y)/rate
    angle = M.OMEGA*(t/60+future)+phase
    speed = M.OMEGA*np.array([0,np.cos(angle),-np.sin(angle)])@coef
    at = V.predict(t+future*60,phase,np.zeros((2,2)))
    return dict(cue=t, samples=len(samples),fixed=t+dt*60, moving=t+future*60,
        speeds=dict(requested=raw['requested'].tolist(),lag=raw['lag'].tolist(),
                    at_moving=at['requested'].tolist(),fit=speed.tolist()))


def analyze():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items()) and p['fit']==train()
    runs = _read(N.ROOT/'summary.json')['rows']
    rows = []
    for i,run in enumerate(runs):
        f = N.ROOT/f'{i}-release.json.gz'
        assert _hash(f)==run['release']['source']
        z = _read(f)
        pred = forecast(*prefix(z),p['fit'])
        onset = z['physical']['onset_tick']
        speed = np.array(z['physical']['velocity'][1:])
        timing = {k:float(abs(pred[k]-onset)*1000/60) for k in ('fixed','moving')}
        errors = {k:float(np.linalg.norm(speed-v)) for k,v in pred['speeds'].items()}
        rows.append(dict(prediction=pred,lead_ms=(onset-pred['cue'])*1000/60,source=_hash(f),
                         time_ms=timing,velocity_mps=errors))
    clock, velocity = [{k:mean(r[key][k] for r in rows) for k in rows[0][key]}
                       for key in ('time_ms','velocity_mps')]
    passed = (len(rows)==12 and min(r['lead_ms'] for r in rows)>80 and
              clock['moving']<=.8*clock['fixed'] and velocity['fit']<=.9*velocity['requested'])
    return dict(protocol=_hash(PLAN),rows=rows,time_ms=clock,velocity_mps=velocity,passed=passed)


def report():
    out = analyze()
    print(out['time_ms'],out['velocity_mps'],out['passed'])
    _write(ROOT/'summary.json',out)


if __name__=='__main__':
    globals()[sys.argv[1]]()
