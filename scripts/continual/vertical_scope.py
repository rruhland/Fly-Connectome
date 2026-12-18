"""CL589. Read the vertical response from other table sources without a departure fit."""
from pathlib import Path
import numpy as np
from . import gravity_axis as motor

ROOT = Path('artifacts/cl589_vertical_scope')


def compare(pairs,slope):
    result = dict(n=len(pairs),passed=False)
    if len(pairs)<2:
        return result
    x,y = np.asarray(pairs).T
    a = motor.estimate(x,y)
    x,y = x-x.mean(),y-y.mean()
    mse = [float(np.mean((y-k*x)**2)) for k in (0,slope,-slope)]
    return dict(n=len(x),slope=a,zero=mse[0],fixed=mse[1],opposite=mse[2],
                passed=len(x)>=8 and mse[1]<mse[0])


def recent(files):
    from . import impact_readout as sensor,recent_table as prior
    from scripts.experimental import tt1065_rotary_transfer as body
    path = prior.source.ROOT/'online/live-0.json.gz'
    files.update([path,sensor.gap.DATA,body.MODEL,prior.study.snapshot.ROOT/'table.npz',
                  prior.study.snapshot.ROOT/'checkpoint.json'])
    files.update(Path(m.__file__) for m in (sensor,sensor.gap,sensor.gap.optical,
        sensor.gap.optical.pass_check,prior,prior.source,prior.study.snapshot,body))
    data = prior.source._read(path)
    assert all(prior.source.digest(k)==h for k,h in data['pins'].items())
    arm = prior.study.snapshot.restore().arm
    with np.load(sensor.gap.DATA) as z:
        shift = z['shift']
    rows = []
    for i,g in enumerate(data['games']):
        obs = [o for p in g['points'] for o in p['obs']]
        ids = [p['card']['id'] for p in g['points'] for _ in range(p['offers'])]
        for j,(r,uid) in enumerate(zip(g['requests'],ids,strict=True)):
            if j>=g['returns']:
                break
            t = r['tick']
            sample = sensor.encounter(arm,shift,[dict(x=o[1],q=o[2]) for o in obs[t:t+60]])
            rows.append(dict(game=i,id=uid,x=float(sample['incoming'][2]),y=float(sample['velocity'][2])))
    assert len(rows)==50
    return rows
