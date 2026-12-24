"""CL941. Carry only public motor response estimates across simulated drops."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import delay_play as prior
from .delay_play import job, base, audit, study, sim

ROOT = Path('artifacts/cl941_drop_memory')
ROLES = ('recall', 'uniform', 'last')
SCRIPT = Path(__file__).with_suffix('.cjs')
INITIAL = np.tile([0., .25, .5, .25, 0., 0., 0., 0.], (3, 1))


def public(r):
    active = [t for t in r['trace'] if t['started'] and not t['stopped']]
    q = np.array([t['measured'][1:4] for t in active]).reshape(-1, 3)
    u = np.array([t['issued'][1:4] for t in active]).reshape(-1, 3)
    unit = 360/4096
    return np.rint(q/unit)*unit, u-np.array(r['prefix']['origin'][1:4])


def features(u):
    du = np.diff(u, axis=0, prepend=0.)
    padded = np.pad(du, ((7, 0), (0, 0)))
    return np.lib.stride_tricks.sliding_window_view(padded, 8, axis=0)[:, :, ::-1]


def remember(memory, q, u):
    if len(q) < 2:
        return
    x = features(u)[:-1].transpose(1, 0, 2)
    gram = x.transpose(0, 2, 1)@x+.25*np.eye(8)
    rhs = np.einsum('ati,ta->ai', x, np.diff(q, axis=0))+.25*INITIAL
    memory.append(np.linalg.solve(gram, rhs[:, :, None])[:, :, 0].tolist())


@contextmanager
def player(g, role, memory):
    with patch.dict(os.environ, CL941_ROLE=role, CL902_LAG=str(g%2),
                    CL941_FITS=json.dumps(memory, allow_nan=False)), sim.play.engine('drop_memory') as engine:
        yield engine


def path(role, g):
    return ROOT/f'{role}-{g}.json.gz'


def run(role):
    import cv2
    cv2.setNumThreads(1)
    assert role in ROLES
    files = {Path(__file__), ROOT/'PROTOCOL.md', SCRIPT, Path(base.__file__), base.SCRIPT, job.SCRIPT,
             Path(job.__file__), Path(sim.motor.__file__), Path(sim.play.__file__), Path(prior.__file__)}
    files.update(SCRIPT.with_name(k+'.cjs') for k in ('desk_response', 'drive_gain', 'body_level',
        'motion_credit', 'flight_direction', 'joint_moments', 'common_lift', 'lag_probe',
        'recorded_motion', 'repeat_settling', 'action_identity'))
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4], False)
    memory = []
    for g in range(4):
        start = process_time()
        rows = []
        with base.setup(g):
            for key, level, angle, j, old in prior.cases(g, files):
                estimate = old['estimate']
                with player(g, role, memory) as engine:
                    prefix = study.start(engine, key, estimate)
                    assert prefix == old['prefix']
                    with job.prepared(angle, level, prefix, key['sign']):
                        r = sim.motor.offer(key, role, model, lambda header, obs: engine(None, obs))
                r.update(level=level, angle=angle, offer=j, prefix=prefix, estimate=estimate,
                         remembered=len(memory))
                remember(memory, *public(r))
                rows.append(r)
                print(role, g, j, len(r['contacts']), len(memory), flush=True)
        sim.play.save(path(role, g), dict(rows=rows, cpu=process_time()-start, fits=memory,
            pins={str(p.resolve().relative_to(Path.cwd())): audit.digest(p) for p in files}))
        files.add(path(role, g))


if __name__ == '__main__':
    run(sys.argv[1])
