"""CL864. Learn a distribution of motor responses from matched table commands."""
from concurrent.futures import ProcessPoolExecutor
import json
from time import process_time
import numpy as np

from . import diverse_rooms as room, phase_transfer as source

ROOT, run, sim, pair = room.ROOT, room.run, room.sim, room.pair
STATE = ROOT/'priors.json'
SCRIPT = 'body_diversity'
ROLES = ('broad', 'fixed', 'narrow', 'single', 'cold', 'wrong')
STEP = 360/4096


def responses(i, varied):
    # Training environments only. Three interacting sources of family variation.
    phase = (i % 8) if varied else None
    lag, gain, bounce = ([1 if phase & (1 << j) else -1 for j in range(3)]
                         if varied else [0, 0, 0])
    early = np.array([.06, .48, .35, .11, 0, 0, 0, 0])
    slow = np.array([0., 0, .16, .42, .30, .12, 0, 0])
    late = np.array([.5+.35*lag, .5-.35*lag, .5+.3*gain])[:, None]
    kernel = (1-late)*early + late*slow
    kernel[:, 2] += .12+.11*bounce
    kernel[:, 5] -= .12+.11*bounce
    return kernel*(1+gain*np.array([.13, .12, -.10]))[:, None]


def learn(x, y):
    gram = np.einsum('tai,taj->aij', x, x)
    b = np.einsum('tai,ta->ai', x, y)
    return np.linalg.solve(gram+.02*np.eye(8), (b+.02*source.PRIOR[:8])[..., None])[..., 0]


def train():
    games = sim.play.read(source.DONOR)['games']
    assert len(games) == 24
    arms = {}
    for name in ('broad', 'narrow'):
        fits, count = [], 0
        for i, game in enumerate(games):
            samples = []
            for p in game['points']:
                changes = source.point_rows(p).x[:, :, :2].mean(axis=-1)*source.RATIO
                u = np.rint(changes/STEP)*STEP
                assert np.abs(u).max() <= 8*STEP
                x = np.lib.stride_tricks.sliding_window_view(
                    np.pad(u, ((7, 0), (0, 0))), 8, axis=0)[:, :, ::-1]
                # The actuator supplies encoders. The learner receives no kernel or phase.
                dq = np.einsum('tak,ak->ta', x, responses(i, name == 'broad'))
                q = np.rint(np.cumsum(dq, axis=0)/STEP)*STEP
                samples.append((x, np.diff(q, axis=0, prepend=0.)))
                count += len(x)
            fits.append(learn(*[np.concatenate(z) for z in zip(*samples, strict=True)]).ravel())
        # Encoder units set the innovation scale. Keep a common floor for new modes.
        cov = np.cov(np.asarray(fits).T) + .025**2*np.eye(24)
        arms[name] = dict(mean=np.mean(fits, axis=0).tolist(), P=(cov/STEP**2).tolist(), count=count)
    assert arms['broad']['count'] == arms['narrow']['count']
    return arms


def prior(arms, role):
    if role == 'cold':
        return dict(mean=source.PRIOR[:8].tolist()*3, P=(4*np.eye(24)).tolist())
    p = arms['narrow' if role in ('narrow', 'single') else 'broad']
    if role != 'wrong':
        return p
    order = np.roll(np.arange(24), -8)
    return dict(mean=np.array(p['mean'])[order].tolist(), P=np.array(p['P'])[order][:, order].tolist())


def bind(engine, g, role):
    initial = prior(json.loads(STATE.read_text()), role)

    def send(header, sample):
        if header is not None:
            header = dict(header, mechanics=run.alternate(g), initial=initial, frozen=role in ('single', 'fixed'))
        return engine(header, sample)
    return send


def path(g):
    return ROOT/f'part-{g}.json.gz'


def generate(g):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    batch = list(room.jobs(g))
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4], False)
    cutoff = json.loads(pair.host.CAL.read_text())['cutoff_ms']
    rows = []
    with (room.view(g), pair.host.delivery(cutoff),
          run.study.control.calibrated_engine(SCRIPT, (d for c, d in batch for _ in ROLES)) as engine):
        for case, d in batch:
            with run.exposure_cache.shared():
                for k in ROLES:
                    with pair.stream(engine) as act:
                        r = run.base.issue(run.arguments(case, k), bind(engine, g, k),
                                           act, model, 59 if case[1] is None else 239)
                    rows.append(r)
                    print(g, r['seed'], k, len(r['contacts']), r['end'], flush=True)
    sim.play.save(path(g), rows)
    return process_time()-start


if __name__ == '__main__':
    start = process_time()
    STATE.write_text(json.dumps(train(), allow_nan=False)+'\n')
    with ProcessPoolExecutor(4) as pool:
        print('CPU', sum(pool.map(generate, room.ROOMS))+process_time()-start)
