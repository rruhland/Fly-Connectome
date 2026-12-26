"""CL1553 post hoc. Start from the CL1517 tape with a powered speed-dependent pair."""
import json
from pathlib import Path

import numpy as np

from .law_conflict import ROOT, search, prior, law, pins, PREFIX

VARIANTS = ('early_index', 'activation')


def evaluate(replay, r, archived, graded, primary):
    assert r['seed'] == archived['seed'] == graded['seed'] == primary['seed']
    params = list(prior.archive.conditions(r, np.array(r['original'])))
    settings = [graded['laws'][l]['settings'] for l in law.LAWS]
    common = [law.calibration(l, .62, 2., 0.) for l in law.LAWS]
    deadline = archived['deadline']
    free = np.array(archived['commands'][law.TAPES.index('free')])
    desired = np.array(primary['desired'])

    def simulate(tapes, index=range(len(law.LAWS)), calibration=settings):
        return np.stack([[replay(p, tapes, calibration[i]) for p in params] for i in index])

    tapes = [free]
    for cut in (r['early'], r['start']):
        movement = {**r, 'commands': [free.tolist()], 'early': cut}
        result, _ = search(simulate, 'joint', movement, deadline, desired)
        prior.check(r, result, 'free')
        tapes.append(result)
    u = np.stack(tapes)
    outcomes = {}
    for key, calibration in [('matched', settings), ('central', common)]:
        h = simulate(u, calibration=calibration)
        counts = np.stack([prior.counts(a, deadline) for a in h])
        np.testing.assert_array_equal(counts[:, :, 0], np.asarray(primary['outcomes'][key]['runs'])[:, :, 3])
        np.testing.assert_array_equal(h[:, :, 0, 0], h[:, :, 1, 0])
        active = (h[..., 3] > 0) & (h[..., 3] < deadline)
        outcomes[key] = dict(robust=counts.min(axis=1).T.tolist(), runs=counts.tolist(),
                             ordinary=active.sum(axis=-1).tolist(), hits=h[:, :, :, :4].tolist())
    stamp = [np.flatnonzero((a != u[0]).any(axis=1)) for a in u[1:]]
    motion = [prior.paired_lift.motion(params[0], a, r['start'], r['stop']) for a in u]
    print(r['seed'], outcomes['matched']['robust'], outcomes['central']['robust'],
          prior.archive.cpu_time(), flush=True)
    return dict(seed=r['seed'], early=r['early'], desired=desired.tolist(),
                change=[int(s[0]) if s.size else None for s in stamp], motion=motion,
                tapes=u[1:].tolist(), outcomes=outcomes)


def main():
    from . import sliding_impact as fork
    path = ROOT/'results.json'
    trial = json.loads(path.read_bytes())
    assert pins([Path(p) for p in trial['pins']]) == trial['pins']
    study = json.loads((law.ROOT/'results.json').read_bytes())
    archived = json.loads((prior.ROOT/'results.json').read_bytes())['rows']
    raw = json.loads(PREFIX.read_bytes())['panels']['CL1508']['rows']
    rows = []
    with law.runtime(fork) as replay:
        for i, primary in zip(np.flatnonzero(study['summary']['minimax_regret']), trial['rows'], strict=True):
            if rows and prior.archive.cpu_time()*(1+1/len(rows)) > 90:
                break
            rows.append(evaluate(replay, raw[i], archived[i], study['rows'][i], primary))
    inputs = [path, Path(__file__), ROOT/'FOLLOWUP.md']
    results = dict(rows=rows, pins=pins(inputs), cpu=prior.archive.cpu_time())
    with (ROOT/'followup.json').open('x') as stream:
        json.dump(results, stream, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
