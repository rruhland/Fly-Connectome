"""Reject table or pedestal interference at the recorded onset before practice."""
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np
from . import stand


def check(proposed=False):
    import mujoco
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as s
    from scripts.experimental.tt29_arm_clearance import ArmClearance
    start = process_time()
    delta = np.array(stand.OFFSETS['both']) if proposed else stand.DELTA
    with patch.object(stand,'DELTA',delta):
        a,m,sim,stock = stand.setup(s)
        guard = ArmClearance(a.model)
        support = a.model.geom('cl026_support').id
        assert support in sim.second
        rows = []
        for r,c,*_ in s.cases(m):
            d = stand.relocate(a,c)
            stand.verify(a,stock,c,d)
            rows.append(dict(prefix=r['prefix'],violations=guard.violations(a.data,update=False)))
        pan = a.model.joint('learner_shoulder_pan')
        idx = a.model.body('learner_shoulder').id
        table = a.model.geom('table').id
        samples = []
        for q in np.linspace(*pan.range,181):
            a.data.qpos[pan.qposadr[0]] = q
            mujoco.mj_forward(a.model,a.data)
            samples.append(min(mujoco.mj_geomDistance(a.model,a.data,int(i),table,.2,None)
                               for i in np.flatnonzero(a.model.geom_bodyid==idx)))
        a.close()
    if proposed:
        assert all(r['violations'] for r in rows) and min(samples)<0
    else:
        assert not any(r['violations'] for r in rows) and min(samples)>0
    result = dict(rows=rows,delta=delta.tolist(),shoulder_min=min(samples),pan_samples=len(samples),
                  script=stand.digest(Path(__file__)),cpu=process_time()-start)
    print(min(samples),result['cpu'])
    path = stand.ROOT/('rejected.json' if proposed else 'clearance.json')
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    check('--rejected' in sys.argv)
