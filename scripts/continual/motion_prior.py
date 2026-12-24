"""CL886. Transfer within-point lag statistics of applied table increments."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import rebound_power as job

ROOT = Path('artifacts/cl886_motion_prior')
SCRIPT = 'motion_prior'
PRIOR = ROOT/'prior.json'
ROLES = ('full', 'temporal', 'permuted', 'frozen')
sim, run, donor, room = job.sim, job.run, job.donor, job.room


def moments(points, length=20):
    # The symmetric zero-mean distribution of each point and its sign mirror.
    total = np.zeros((length+1, 3, 3))
    for u in points:
        for k in range(min(length+1, len(u))):
            total[k] += u[k:].T @ u[:len(u)-k]
    scale = np.sqrt(np.diag(total[0]))
    lags = .9*total/np.outer(scale, scale)
    lags[0] += .1*np.eye(3)
    return lags


def train():
    src = donor.source
    games = sim.play.read(src.DONOR)['games']
    assert len(games) == 24 and all(g['complete'] for g in games)
    points = [src.point_rows(p).x[:, :, :2].sum(2) for g in games for p in g['points']]
    return dict(points=len(points), samples=sum(map(len, points)), lags=moments(points).tolist())


def prior(lags, role):
    if role == 'temporal':
        return np.trace(lags, axis1=1, axis2=2)[:, None, None]*np.eye(3)/3
    if role == 'permuted':
        return np.roll(lags, (-1, -1), axis=(1, 2))
    assert role in ('full','frozen')
    return lags


def path(g):
    return ROOT/f'part-{g}.json.gz'


def batch(g):
    return [pair for pair in room.jobs(g) if pair[0][3] in (0, 1, 3)]


def begin(engine, g, role):
    lags = prior(np.asarray(json.loads(PRIOR.read_text())['lags']), role).tolist()
    initial = donor.prior(json.loads(donor.STATE.read_text()), 'broad')
    if role == 'frozen':
        initial = dict(initial, P=np.zeros((24, 24)).tolist())

    def send(header, obs):
        if header is not None:
            header = dict(header, mechanics=run.alternate(g), initial=initial, lags=lags)
        return engine(header, obs)
    return send


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    cases = batch(g)
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4], False)
    cutoff = json.loads(donor.pair.host.CAL.read_text())['cutoff_ms']
    rows = []
    with (room.view(g), donor.pair.host.delivery(cutoff),
          run.study.control.calibrated_engine(SCRIPT,(d for c,d in cases for _ in ROLES)) as engine):
        for case,d in cases:
            with run.exposure_cache.shared():
                for k in ROLES:
                    with donor.pair.stream(job.prev.wrap(engine,'center')) as act:
                        r = run.base.issue(run.arguments(case,k),begin(engine,g,k),act,model,59)
                    rows.append(r)
                    print(g,r['seed'],k,len(r['contacts']),r['end'],flush=True)
    sim.play.save(path(g),rows)
    return process_time()-start


if __name__ == '__main__':
    start = process_time()
    PRIOR.write_text(json.dumps(train(),allow_nan=False)+'\n')
    with ProcessPoolExecutor(4) as pool:
        print('CPU',sum(pool.map(generate, room.ROOMS))+process_time()-start)
