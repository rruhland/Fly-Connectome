"""CL1553. Privileged movement search on the three CL1549 conflicting releases."""
import json
from pathlib import Path

import numpy as np

from . import impact_law as law
from .impact_law import prior, PREFIX, pins

ROOT = Path('artifacts/cl1553_law_conflict')
MODES = ('speed', 'joint')


def rank(h, tapes, desired, deadline, start, stop):
    # law x stress x tape x impact x measurement
    n = np.stack([prior.counts(a, deadline) for a in h])
    robust = n.min(axis=1)
    loss = np.maximum(desired[:, None]-robust, 0)
    target = np.minimum(n+1, desired[:, None, None])
    row, stress, tape = np.indices(n.shape)
    lift, rise, r, t, _ = h[row, stress, tape, target, :5].transpose(3, 0, 1, 2)
    margin = np.minimum(np.minimum(lift/.05, rise/.045), 1.2)
    margin = np.where((t > 0) & (t < deadline), .2+.8*margin.clip(0)+.1*(1-r/.076), 0.)
    slack = margin.min(axis=1)
    jerk = np.diff(tapes[:, start-1:stop+1, 1:4], n=3, axis=1)
    return (20*robust.min(axis=0)-4*loss.sum(axis=0)+.5*slack.mean(axis=0)
            +.4*slack.min(axis=0)-.1*np.minimum(1., (jerk**2).mean(axis=(1, 2))/60.))


def search(simulate, mode, r, deadline, desired):
    index = [1] if mode == 'speed' else list(range(len(law.LAWS)))
    rng = np.random.default_rng(15530000+r['seed'])
    limits = {**r, 'start': r['early']}
    elite = np.array(r['commands'])
    progress = []
    for step in range(prior.EPOCHS):
        u = prior.propose(limits, elite, rng, 'free')
        h = simulate(u, index)
        scores = rank(h, u, desired[index], deadline, r['start'], r['stop'])
        order = np.argsort(-scores, kind='stable')
        _, new = np.unique(scores[order], return_index=True)
        elite = u[order[np.sort(new)[:12]]]
        progress.append(float(scores[order[0]]))
    prior.check(limits, elite[0], 'free')
    assert np.min(np.diff(progress)) >= -1e-10
    return elite[0], progress


def evaluate(replay, r, archived, graded, desired):
    params = list(prior.archive.conditions(r, np.array(r['original'])))
    settings = [graded['laws'][l]['settings'] for l in law.LAWS]
    common = [law.calibration(l, .62, 2., 0.) for l in law.LAWS]
    deadline = archived['deadline']

    def simulate(tapes, index=range(len(law.LAWS)), calibration=settings):
        return np.stack([[replay(p, tapes, calibration[i]) for p in params] for i in index])

    tapes = list(np.array(archived['commands']))
    progress = {}
    for mode in MODES:
        result, progress[mode] = search(simulate, mode, r, deadline, desired)
        tapes.append(result)
    u = np.stack(tapes)
    outcomes = {}
    for key, calibration in [('matched', settings), ('central', common)]:
        h = simulate(u, calibration=calibration)
        counts = np.stack([prior.counts(a, deadline) for a in h])
        if key == 'matched':
            old = [graded['laws'][l]['runs'] for l in law.LAWS]
            np.testing.assert_array_equal(counts[:, :, :5], old)
        for i in (-2, -1):
            np.testing.assert_array_equal(h[:, :, i, 0], h[:, :, 0, 0])
        active = (h[..., 3] > 0) & (h[..., 3] < deadline)
        outcomes[key] = dict(robust=counts.min(axis=1).T.tolist(), runs=counts.tolist(),
                             ordinary=active.sum(axis=-1).tolist(), hits=h[:, :, -2:, :4].tolist())
    stamp = [np.flatnonzero((a != u[0]).any(axis=1)) for a in u[-2:]]
    motion = [prior.paired_lift.motion(params[0], a, r['start'], r['stop']) for a in (u[0], u[-2], u[-1])]
    print(r['seed'], outcomes['matched']['robust'], outcomes['central']['robust'],
          prior.archive.cpu_time(), flush=True)
    return dict(seed=r['seed'], early=r['early'], desired=desired.tolist(),
                change=[int(s[0]) if s.size else None for s in stamp], motion=motion,
                tapes=u[-2:].tolist(), progress=progress, outcomes=outcomes)


def main():
    from . import sliding_impact as fork
    path = law.ROOT/'results.json'
    study = json.loads(path.read_bytes())
    assert pins([Path(p) for p in study['pins']]) == study['pins']
    old = prior.ROOT/'results.json'
    archived = json.loads(old.read_bytes())['rows']
    raw = json.loads(PREFIX.read_bytes())['panels']['CL1508']['rows']
    idx = np.flatnonzero(study['summary']['minimax_regret'])
    assert [raw[i]['seed'] for i in idx] == [150219, 150220, 150221]
    rows = []
    with law.runtime(fork) as replay:
        for i in idx:
            if rows and prior.archive.cpu_time()*(1+1/len(rows)) > 100:
                break
            desired = np.array(study['summary']['oracle'][i])
            rows.append(evaluate(replay, raw[i], archived[i], study['rows'][i], desired))
    inputs = [path, old, PREFIX, Path(__file__), ROOT/'PROTOCOL.md', Path(law.__file__),
              Path(prior.__file__), Path(prior.paired_lift.__file__), Path(prior.archive.__file__)]
    results = dict(rows=rows, pins=pins(inputs), cpu=prior.archive.cpu_time())
    with (ROOT/'results.json').open('x') as stream:
        json.dump(results, stream, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
