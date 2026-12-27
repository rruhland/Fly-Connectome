"""CL1779. Sensitivity of the delivered movements to launch changes."""
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import flight_factors as features, wrist_recall_play as player
from .readiness_margin import sim, timing, fork, repeat_cause, score
from .timing_margin import replay
from .wrist_recall_score import ROOT, MODES, METRICS


def grade(h, stop):
    """Last axes select physical encounter and the five contact measurements."""
    x = h[..., 1:, :]
    visible = (x[..., 3] > 0) & (x[..., 3] < stop)
    height = visible & (x[..., 1] >= .045)
    active = height & (x[..., 0] > .05)
    def count(mask):
        return np.cumprod(mask, axis=-1).sum(axis=-1)
    return np.stack([count(active), count(height), count(active & (x[..., 1] >= .05))], axis=-1)


def sensitivity(evaluate, film, peers, reference):
    p = np.array(film['params'])
    u = np.array(film['tape'])[None]
    limit = (film['stop']+p[107])/30
    hits = np.stack([evaluate(timing.desynchronize(p, i), u)[0] for i in range(-6, 7)])
    expected = np.asarray(film['expected']).reshape(-1, 5)
    np.testing.assert_allclose(hits[6, hits[6, :, 3] > 0], expected, atol=1.e-7, rtol=0)
    phases = grade(hits, limit)
    np.testing.assert_array_equal(phases[6], [reference[k] for k in METRICS])
    grid = np.stack([[evaluate(features.launch(p, v, s), u)[0]
                      for s in peers] for v in peers])
    j = film['group']*6+film['offer']
    np.testing.assert_allclose(grid[j, j], hits[6], atol=1.e-7, rtol=0)
    return dict(seed=film['seed'], motion_error=film['measured'], timing=phases.tolist(),
                release=grade(grid, limit).tolist())


def summarize(rows, ids):
    result = {}
    for k, data in rows.items():
        turns = np.array([data[i]['timing'] for i in ids])
        releases = np.array([data[i]['release'] for i in ids])
        result[k] = dict(nominal=turns[:, 6].sum(0).tolist(), floor=turns.min(1).sum(0).tolist(),
                         average=releases.sum(0).mean((0, 1)).tolist(),
                         groups=[releases[np.array(ids)//6 == g].sum(0).mean((0, 1)).tolist()
                                 for g in range(3)])
    return result


def main():
    files = [ROOT/'SENSITIVITY.md', Path(__file__), replay.JS, sim.CPP, sim.FIT, fork.CONTACT,
             sim.base.SCRIPT, player.setup.base.JS, *(Path(m.__file__) for m in (
             player, replay, timing, sim, fork, timing.ref, timing.ref.body, sim.base, features,
             repeat_cause, score))]
    records, keys = {k: [] for k in MODES}, []
    driver = player.Driver()
    for g in range(3):
        path = ROOT/f'check-{g}.json'
        files.append(path)
        keys.extend(json.loads(path.read_bytes())['rows'][:6])
        with patch.object(replay, 'roster', player), patch.dict(replay.MODES, dict.fromkeys(MODES, driver)):
            for k in MODES:
                files.extend([driver.path(g, k), ROOT/f'cost-{k}-{g}.json'])
                records[k].extend(replay.capture(g, k))
        print('Captured', g, score.past.job.base.cpu(), flush=True)
    peers = [r['params'] for r in records['prior']]
    rows = {}
    with fork.runtime() as evaluate:
        for k in MODES:
            rows[k] = []
            for record, ref in zip(records[k], keys, strict=True):
                assert record['seed'] == ref['seed']
                rows[k].append(sensitivity(evaluate, record, peers, ref[k]))
    windows = dict(all=range(6), changed=(2, 3), restored=(4, 5))
    stats = {name: summarize(rows, [i for i in range(18) if i%6 in js]) for name, js in windows.items()}
    result = dict(metrics=METRICS, scores=stats, rows=rows,
                  cpu=score.past.job.base.cpu(), pins=repeat_cause.pins(files))
    with (ROOT/'margin.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))
    print('Mechanical sensitivity', result['cpu'])


if __name__ == '__main__':
    main()
