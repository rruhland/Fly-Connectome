"""CL545. Build a motor and a contact response only from the CL540 online arm."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import surface_loss as split, servo_flow as source, drop_views as views
from .surface_loss import job, reflex, prior
from .wrist_exchange import study

ROOT = Path('artifacts/cl545_recent_table')
MODEL = ROOT/'recent.npz'
ROLES = ('recent','frozen','simple','older','hold')
RIGS = (views.RigChange((-.31,-.32,.68),50.,(3,-2,2),(3,-5,3),1.06),
        views.RigChange((.36,-.41,.55),57.,(-4,3,4),(-6,5,-3),.96))
RELEASES = (((-.009,.006,.236),(.043,-.02,.027)),((.009,-.006,.256),(-.043,.02,-.035)))
CONDITIONS = (
    dict(gain=.976, mass=.978, paddle_mass=1.09, delay_steps=1, friction=.97, damping=.955,drag=1.08),
    dict(gain=.895, mass=1.057, paddle_mass=1.29, delay_steps=4, friction=.87, damping=1.155,drag=.91))


def condition(i):
    if i not in range(4):
        raise ValueError(i)
    return RELEASES[i%2], (CONDITIONS[i//2], 2)


def export():
    sys.setrecursionlimit(6000)
    from . import impact_readout as sensor
    from scripts.experimental import tt1065_rotary_transfer as body
    t0 = process_time()
    live = source.ROOT/'online/live-0.json.gz'
    files = {Path(__file__), ROOT/'PROTOCOL.md', live, sensor.gap.DATA,
             study.snapshot.ROOT/'table.npz', study.snapshot.ROOT/'checkpoint.json'}
    files.update(Path(m.__file__) for m in (body, sensor, sensor.gap, sensor.gap.optical,
        sensor.gap.optical.pass_check, source, split, study.snapshot, study.snapshot.achieved_motion))
    data = source._read(live)
    assert all(source.digest(k)==h for k,h in data['pins'].items())
    arm = study.snapshot.restore().arm
    model = study.snapshot.achieved_motion.Policy(study.snapshot.restore().stride)
    with np.load(sensor.gap.DATA) as z:
        shift = z['shift']
    steering, speeds, curve = [], [], []
    for g in data['games']:
        obs = [o for p in g['points'] for o in p['obs']]
        actions = [a for p in g['points'] for a in p['actions']]
        for j, r in enumerate(g['requests']):
            model.reset()
            t = r['tick']
            for i in range(t,min(t+46,r.get('recovery',len(obs)))):
                model.observe(*obs[i][2:],True)
                model.record(actions[i])
            ticks = [dict(x=o[1],q=o[2]) for o in obs[t:t+60]]
            sample = sensor.encounter(arm,shift,ticks)
            if sample is None:
                continue
            v, n, u = (sample[k] for k in ('incoming','n','velocity'))
            if j < g['returns']:
                steering.append((v[0]/np.linalg.norm(v),n[0]))
            out = [(k,d['x']) for k,d in enumerate(ticks)
                   if k>sample['time'] and d['x'] is not None and d['x'][4]>.85]
            w = sensor.labels(sample['time'],0,out)[0][1]
            if np.isfinite(w).all():
                speeds.append(((u-v)@n,(w-u)@n))
        x,y = np.asarray(steering).T
        curve.append(dict(pairs=model.n,wins=len(x),departures=len(speeds),
                     drive=split.loss(*np.asarray(speeds).T),steer=x@y/(x@x)))
    effect = np.array([[curve[-1]['drive']],[curve[-1]['steer']]])
    np.savez_compressed(MODEL,gram=model.gram,target=model.target,n=model.n,effect=effect)
    files.add(MODEL)
    print(curve[0],curve[-1])
    source.base._write(ROOT/'fit.json',dict(curve=curve,rigs=list(map(asdict,RIGS)),cpu=process_time()-t0,
        pins={str(f.resolve().relative_to(Path.cwd())):source.digest(f) for f in files}))


def transform(role, make, *args):
    if role == 'hold':
        return make('hold',*args)
    if role == 'older':
        return split.transform('split',make,*args)
    step = make('frozen' if role=='frozen' else 'online',*args)
    bus = step.__self__
    old = bus.player
    model = study.snapshot.achieved_motion.Policy(old.stride)
    with np.load(MODEL) as z:
        effect = z['effect'] if role!='simple' else np.array([[.05],[-.5]])
        model.gram, model.target, model.n = z['gram'], z['target'], int(z['n'])
    bus.player = reflex.Player(old.arm,bus.limits,model,effect,old.learn)
    bus.player.flight = prior.job.Exposure(bus.player.flight)
    return step


def run(i):
    fit = ROOT/'fit.json'
    assert all(source.digest(k)==v for k,v in json.loads(fit.read_text())['pins'].items())
    with patch.dict(views.RIGS,dict(zip(('high','shifted'),RIGS))), patch.object(prior,'condition',condition):
        job.run(i,ROOT,ROLES,transform,(Path(__file__), Path(views.__file__), Path(split.__file__),
                Path(reflex.__file__),MODEL,fit))


if __name__ == '__main__':
    if sys.argv[1]=='export':
        export()
    else:
        run(int(sys.argv[1]))
