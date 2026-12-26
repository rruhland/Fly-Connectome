"""CL1517. Offline coordination and per-contact restitution diagnostics."""
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import motion_alternative as archive, paired_lift
from .paired_lift_prefix import PREFIX, pins

ROOT = Path('artifacts/cl1517_contact_budget')
BATCH, EPOCHS = 96, 18
SEARCH = ('fixed', 'up', 'free', 'later')


@contextmanager
def changed(fork, impact):
    """Change the normal law and the corresponding tangential cap in memory."""
    if impact not in (2, 3):
        raise ValueError(impact)
    cpp = fork.source()
    assert cpp.count('s.elastic') == 2
    alternate = cpp.replace('s.elastic', f'(count>={impact-1}?.84:s.elastic)')
    with ExitStack() as stack:
        with patch.object(fork, 'source', lambda: alternate):
            call = stack.enter_context(fork.runtime())
        yield call


def lock(r):
    return int(np.ceil(30*r['checks'][0][0][3]-r['params'][107]-1.e-8))


def project(r, demands, mode):
    """Apply pitch rates with the same acceleration and position saturations."""
    base = np.array(r['commands'][0])
    origin = np.array(r['params'][111:114], int)
    lo, hi = np.maximum(-34, origin-34), np.minimum(34, origin+34)
    out = np.broadcast_to(base, (len(demands), *base.shape)).copy()
    start, stop, cross = r['start'], r['stop'], r['k']
    cut = start if mode == 'free' else lock(r)
    assert 2 <= start <= cut < stop < len(base) and start < cross < stop
    fixed = start if mode == 'up' else cut
    prev = out[:, fixed-1, 1:4]
    rate = prev-out[:, fixed-2, 1:4]
    for j in range(fixed, stop):
        a = 7 if j < cross else 4
        aim = -8 if j < cut else np.rint(demands[:, j])
        request = np.clip(aim, np.maximum(-8, rate-a), np.minimum(8, rate+a))
        next_position = np.clip(prev+request, lo, hi)
        out[:, j, 1:4] = next_position
        rate = next_position-prev
        prev = next_position
    out[:, stop:, 1:4] = prev[:, None, :]
    return out


def counts(h, deadline):
    active = ((h[:, :, 1:, 0] > .05) & (h[:, :, 1:, 1] >= .045) &
              (h[:, :, 1:, 3] < deadline))
    return np.cumprod(active, axis=2).sum(axis=2)


def scores(h, tapes, deadline, start, stop):
    """Keep the worst run primary. Reward interior pairs and closeness on the next."""
    n = counts(h, deadline)
    i = np.minimum(n+1, h.shape[2]-1)
    speed, rise, radius, time, _ = h[np.arange(len(h))[:, None], np.arange(len(tapes)), i].transpose(2, 0, 1)
    touch = (time > 0) & (time < deadline)
    nearly = touch*(.15 + .6*np.minimum(rise/.045, 1.) +
                    .15*np.clip(speed/.05, 0, 1) + .1*(1-radius/.076))
    pair = h[:, :, 1:3]
    inside = (n.min(axis=0) >= 2) & (pair[:, :, :, 2].max(axis=(0, 2)) <= .066)
    room = (np.clip(pair[:, :, :, 1]/.09, 0, 1) - .45*pair[:, :, :, 2]/.076)
    room = np.where(pair[:, :, :, 3] > 0, room, -.5)
    jerk = np.diff(tapes[:, start-1:stop+1, 1:4], n=3, axis=1)
    cost = np.minimum(1, (jerk**2).mean(axis=(1, 2))/60)
    return (n.min(0)+.12*np.minimum(n.mean(0)-n.min(0), 1.)+.16*inside+.33*nearly.mean(0)
            +.15*nearly.min(0)+.08*room.mean(axis=(0, 2))-.04*cost)


def propose(r, elite, rng, mode):
    base = np.array(r['commands'][0])
    velocity = np.diff(elite[:, :, 1:4], axis=1, prepend=elite[:, :1, 1:4])
    d = velocity[rng.integers(len(velocity), size=BATCH)].astype(float)
    z = rng.normal(size=(BATCH, len(base), 4))
    z[:, 1:-1] = .4*(z[:, :-2]+2*z[:, 1:-1]+z[:, 2:])
    start = rng.integers(r['start'], r['stop'], (BATCH, 1, 1))
    duration = rng.integers(2, 15, (BATCH, 1, 1))
    t = np.arange(len(base))[None, :, None]
    mask = (start <= t) & (t < start+duration)
    mask[::3] = True
    d += mask*rng.choice([1., 2., 4., 8.], (BATCH, 1, 1))*(z[:, :, :3]+z[:, :, 3:])
    d[:len(velocity)] = velocity
    return project(r, d, mode)


def check(r, u, mode):
    base = np.array(r['commands'][0])
    origin = np.array(r['params'][110:115], int)
    assert np.all(u[:r['start']] == base[:r['start']])
    assert np.all(u[r['stop']:] == u[r['stop']-1])
    assert np.array_equal(u[:, ::4], base[:, ::4])
    assert np.max(abs(u)) <= 34 and np.max(abs(u-origin)) <= 34
    assert np.max(abs(np.diff(u, axis=0))) <= 8
    # Reconstruct requested increments. An outward clipped proposal can be
    # reproduced by requesting the delivered step at that same boundary.
    delta = np.diff(u[:, 1:4], prepend=u[:1, 1:4], axis=0)
    rebuilt = project(r, delta[None], mode)[0]
    assert np.array_equal(u, rebuilt)


def search(r, mode, call):
    rng = np.random.default_rng(15170000+r['seed'])
    params = list(archive.conditions(r, np.array(r['original'])))[:3]
    elite = np.array(r['commands'])
    progress = []
    for step in range(EPOCHS):
        u = propose(r, elite, rng, mode)
        h = np.stack([call(p, u) for p in params])
        f = scores(h, u, (r['params'][107]+r['stop'])/30, r['start'], r['stop'])
        order = np.argsort(-f, kind='stable')
        _, new = np.unique(f[order], return_index=True)
        elite = u[order[np.sort(new)[:12]]]
        progress.append(float(f[order[0]]))
    check(r, elite[0], mode)
    assert np.min(np.diff(progress)) >= -1e-10
    return elite[0], progress


def matching(reference, alt, impact):
    """All impacts up to and including the switched one must have identical approach."""
    before = reference[:, :impact]
    np.testing.assert_array_equal(before[:, :, [0, 2, 3, 4]], alt[:, :impact, :][:, :, [0, 2, 3, 4]])
    np.testing.assert_array_equal(before[:, :impact-1, 1], alt[:, :impact-1, 1])


def evaluate(r, normal, second, third):
    tapes = [np.array(r['commands'][0])]
    progress = {}
    for mode in SEARCH:
        tape, progress[mode] = search(r, mode, second if mode == 'later' else normal)
        tapes.append(tape)
    u = np.array(tapes)
    params = list(archive.conditions(r, np.array(r['original'])))
    def outcomes(call):
        return np.stack([call(p, u) for p in params])
    h = outcomes(normal)
    strong = outcomes(second)
    changed_third = outcomes(third)
    for i in range(len(tapes)):
        matching(h[:, i], strong[:, i], 2)
        matching(h[:, i], changed_third[:, i], 3)
    for i in (1, 4):
        matching(h[:, 0], h[:, i], 1)
    checks = np.array(r['checks'][0])
    np.testing.assert_allclose(h[0, 0, :len(checks)], checks, atol=1e-9, rtol=0)
    deadline = (r['stop']+params[0][107])/30
    def report(result):
        return dict(runs=counts(result, deadline).tolist(), raw=[archive.history.runs(a).tolist() for a in result],
                    hits=result[:, :, :5].tolist())
    motion = [paired_lift.motion(params[0], tape, r['start'], r['stop']) for tape in tapes]
    return dict(seed=r['seed'], start=r['start'], stop=r['stop'], lock=lock(r), deadline=deadline,
                commands=u.tolist(), progress=progress, motion=motion,
                ordinary=report(h), second=report(strong), third=report(changed_third))


def main():
    from . import sliding_impact as fork
    source = json.loads(PREFIX.read_bytes())
    assert pins([Path(p) for p in source['pins']]) == source['pins']
    raw = source['panels']['CL1508']['rows']
    files = [PREFIX, ROOT/'PROTOCOL.md', Path(__file__), Path(archive.__file__), Path(paired_lift.__file__),
             Path(fork.__file__), fork.CONTACT, fork.sim.CPP]
    rows = []
    with fork.runtime() as normal, changed(fork, 2) as second, changed(fork, 3) as third:
        for r in raw:
            if rows and r['offer'] == 0 and archive.cpu_time()*(1+3/len(rows)) > 160:
                break
            item = evaluate(r, normal, second, third)
            rows.append(item)
            n = np.array(item['ordinary']['runs']).min(axis=0)
            print(r['seed'], n, 'changed', np.array(item['second']['runs']).min(axis=0)[-1],
                  'CPU', archive.cpu_time(), flush=True)
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(rows=rows, cpu=archive.cpu_time(), pins=pins(files)), f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
