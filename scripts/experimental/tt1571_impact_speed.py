"""Estimate blade center speed at table impact from recorded public observations."""
from statistics import mean
from pathlib import Path

import numpy as np

from . import tt1570_moving_table as M
from .tt4_transfer_trial import _hash, _read, _write


def observe(history, eye):
    # The incoming feeds travel in a vertical plane. Recover its lateral
    # coordinate from wrist silhouettes. Use the gripper centerline if unseen.
    body = M.T.C.A.Arm()
    poses = body.pose(np.array([r['q'] for r in history]))
    lateral = [r['wrist'][0] for r in history if r['wrist'] and abs(r['wrist'][0])<.05]
    x = np.median(lateral) if lateral else poses[0,0]
    sightings = []
    for j,r in enumerate(history):
        if r['ray'] is None:
            continue
        if sightings and j-sightings[-1][0]>2:
            break
        ray = np.array(r['ray'])
        y = eye[1]+(x-eye[0])*ray[1]/ray[0]
        sightings.append((j,y))
    # Exclude the final partly occluded frame.
    samples = sightings[-8:-1]
    assert len(samples)>=4
    times, depth = np.array(samples).T
    rate, origin = np.polyfit(times, depth, 1)
    assert rate<0.
    gaps = origin+rate*np.arange(len(poses))-poses[:,1]-.026
    i = int(np.nonzero(gaps<=0)[0][0])
    t = i-1 + gaps[i-1]/(gaps[i-1]-gaps[i])
    assert i>1 and i+1<len(poses)
    velocity = np.gradient(poses[:,1:3], axis=0)*60
    achieved = velocity[i-1]+(t-i+1)*(velocity[i]-velocity[i-1])
    return dict(tick=float(t), lateral_m=float(x), wrist=len(lateral),
                rays=len(samples), speed=achieved.tolist())


def basis(t, phase):
    angle = M.OMEGA*t/60+phase
    return [float(np.cos(angle)),float(np.sin(angle))]


def fit(rows):
    x = [basis(v['tick'],phase) for v,phase in rows]
    y = [v['speed'] for v,phase in rows]
    return np.linalg.lstsq(x,y,rcond=None)[0]


def predict(t, phase, coef):
    body = M.T.C.A.Arm()
    axis = np.eye(5)[1]
    lag = M.J.D.M.lag(body.motion,axis,M.OMEGA)
    amplitude = body.tangent(np.array(M.HOME))[1:3,1]*M.OMEGA*M.AMPLITUDE
    return {'requested':amplitude*basis(t,phase)[0],
            'lag':amplitude*basis(t-60*lag,phase)[0],
            'fit':np.array(basis(t,phase))@coef}


def analyze():
    plan = _read(M.PLAN)
    assert all(_hash(Path(f))==v for f,v in plan['pins'].items())
    data, rows, training = [], [], []
    for i,job in enumerate(plan['jobs']):
        f = M.ROOT/f'trial-{i}.json.gz'
        z = _read(f)
        assert z['protocol']==_hash(M.PLAN)
        for j,h in enumerate(z['history']):
            assert h['command']==M.command(j,job['phase'],z['stride']).tolist()
        obs = observe(z['history'],z['eye'])
        if job['role']=='fit':
            training.append((obs,job['phase']))
        data.append((obs, job, z['physical'], _hash(f)))
    coef = fit(training)
    for obs,job,physical,source in data:
        assert physical['incoming'] and physical['clean'] and physical['detached']
        actual = np.array(physical['velocity'][1:])
        prediction = predict(obs['tick'],job['phase'],coef)
        error = {k:float(np.linalg.norm(v-actual)) for k,v in prediction.items()}
        error['observed'] = float(np.linalg.norm(np.array(obs['speed'])-actual))
        rows.append(dict(source=source, observation=obs, job=job, native=actual.tolist(),
                         predictions={k:v.tolist() for k,v in prediction.items()}, error=error,
                         dt_ms=(obs['tick']-physical['onset_tick'])*1000/60))
    held = [r for r in rows if r['job']['role']=='test']
    def summarize(group):
        return {k:mean(r['error'][k] for r in group) for k in group[0]['error']}
    groups = {str(i):summarize([r for r in held if r['job']['index']==i])
              for i in sorted({r['job']['index'] for r in held})}
    passed = all(g['fit']<=.75*g['requested'] for g in groups.values())
    return dict(protocol=_hash(M.PLAN), analysis=_hash(Path(__file__)), rows=rows,
                coefficients=coef.tolist(), mean_mps=summarize(held), groups=groups, passed=passed)


if __name__ == '__main__':
    out = analyze()
    _write(M.ROOT/'summary.json',out)
    print(out['groups'],out['mean_mps'],out['passed'])
