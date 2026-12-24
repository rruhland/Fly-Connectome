"""CL902. Automatic practice on the same body that will receive the first offer."""
from contextlib import contextmanager
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys
from time import process_time
from unittest.mock import patch
import numpy as np

from . import active_ready_score as check, support_relock_play as guard
from .active_ready_score import job, study, sim, prior, verify, audit

ROOT=Path('artifacts/cl902_ready_response')
ROLES=('warm','cold','locked','cross')
SCRIPT=Path(__file__).with_suffix('.cjs')
original_movement=job.movement


@lru_cache(None)
def move(lag, sign):
    env=dict(os.environ, CL902_ROLE='warm', CL902_LAG=str(lag))
    output=json.loads(subprocess.check_output(['node', str(SCRIPT), 'capture', str(sign)], env=env))
    original=original_movement(sign)
    assert len(output['trace'])==180
    assert all(t['issued']==b['issued'] for t,b in zip(output['trace'],original['trace'],strict=True))
    assert (output==original)==(lag==0)
    return output


@contextmanager
def setup(g):
    lag=g%2
    with patch.object(job, 'movement', lambda sign:move(lag,sign)), \
          patch.object(sim.motor.long_offer, 'LAST', 59), \
          patch.object(sim.motor.motion, 'Identity', guard.Guard), \
          job.panel.scene.view(g,9020+g,(-9.,7.,4.,-6.)):
        yield


def offers(g):
    for j in range(4):
        key=dict(seed=90201+4*g+j,sign=(0,-1,1)[(j+g)%3],flex=g>=2,
                 mode='slow' if g in (0,3) else 'roll',swap=False)
        yield key, (.70,.79,.83)[(j+g)%3] if j<3 else None, (-2.5,0.,2.5)[(j+2*g)%3], j


def calibrated(g, files):
    models=audit.load(job.score.ROOT/'results.json', files)['both']['models']
    baseline=audit.load(job.job.ROOT/'results.json', files)
    for key,level,angle,j in offers(g):
        raw=job.capture(key,angle,level)
        pred=job.infer(raw, models, baseline)
        yield key,level,angle,j,raw,pred['broad']


@contextmanager
def player(g, role):
    with patch.dict(os.environ, CL902_ROLE=role, CL902_LAG=str(g%2)), sim.play.engine('ready_response') as engine:
        yield engine


def path(g):
    return ROOT/f'games-{g}.json.gz'


def run(g):
    import cv2
    cv2.setNumThreads(1)
    start=process_time()
    files={Path(m.__file__) for m in (check, job, study, sim.motor, prior, verify, guard, guard.test,
                                    guard.test.separation, guard.test.identity_gap, job.score, job.score.learn)}
    files.update((Path(__file__),SCRIPT,ROOT/'PROTOCOL.md',job.SCRIPT,*job.job.paths()))
    files.update(SCRIPT.with_name(name+'.cjs') for name in ('drive_gain','body_level','motion_credit',
        'flight_direction','joint_moments','common_lift','lag_probe','recorded_motion','repeat_settling'))
    model=sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4],False)
    # Retain the original implementation to check the undelayed simulator.
    for sign in (-1,0,1):
        move(g%2,sign)
    rows=[]
    with setup(g):
        cases=list(calibrated(g,files))
        for role in ROLES:
            with player(g,role) as engine:
                for key,level,angle,j,raw,estimate in cases:
                    prefix=study.start(engine,key,estimate)
                    with job.prepared(angle,level,prefix,key['sign']):
                        r=sim.motor.offer(key,role,model,lambda header,obs:engine(None,obs))
                    r.update(level=level,angle=angle,offer=j,prefix=prefix,estimate=estimate)
                    rows.append(r)
                    print(g,role,j,len(r['contacts']),flush=True)
    sim.play.save(path(g),dict(rows=rows,calibration=[c[4] for c in cases],cpu=process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):audit.digest(p) for p in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
