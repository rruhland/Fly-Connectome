"""CL1743. Factor the variability of the first departure within fixed contexts."""
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import level_exchange as tilt, timing_margin as records
from .timing_margin import repeat_cause as grade, fork, sim, score

ROOT = Path('artifacts/cl1743_flight_factors')
SOURCE = records.ROOT/'results.json.gz'


def launch(base, velocity, spin):
    p = np.array(base, dtype=float)
    # The branch starts one read into free fall, before the first contact.
    p[115:117] += (np.array(velocity[118:120])-p[118:120])*(p[107]/30)
    p[118:120] = velocity[118:120]
    p[138:141] = spin[138:141]
    return p


def run(simulate, row, peers, name):
    r = row[name]
    data = r['film']
    original = np.asarray(data['params'])
    assert original[107] == 1 and abs(original[120]+9.81/30) < 1e-10
    variants = [d[name]['film']['params'] for d in peers]
    u = np.array(data['tape'])[None]
    v = row['offer']
    assert peers[v]['seed'] == row['seed']
    out = np.stack([[simulate(launch(original, vel, spin), u)[0]
                     for spin in variants] for vel in variants])
    assert (out[:, :, 0, 3] > 0).all()
    center = out[v, v]
    expected = np.array(data['expected']).reshape(-1, 5)
    cols = [0, 1, 3, 4]
    np.testing.assert_allclose(center[center[:, 3] > 0][:, cols], expected[:, cols],
                               rtol=0, atol=1e-7)
    lifts = grade.counts(out, r['limit'])
    high = grade.counts(out, r['limit'], 50)
    assert lifts[v, v] == r['hits'][6] and high[v, v] == r['high'][6]
    d = original.copy()
    d[138:141] = 0.
    fixed = simulate(d, u)[0]
    return dict(y=(1000*out[:, :, 0, 2]).tolist(), powers=lifts.tolist(), high=high.tolist(),
                flat=float(1000*fixed[0, 2]), neutral=int(grade.counts(fixed, r['limit'])),
                very=int(grade.counts(fixed, r['limit'], 50)))


def decompose(y):
    overall = y.mean()
    setup = y.mean((1, 2, 3), keepdims=True)
    context = y.mean((2, 3), keepdims=True)
    velocity = y.mean(3, keepdims=True)-context
    spin = y.mean(2, keepdims=True)-context
    residual = y-context-velocity-spin
    def ms(x):
        return float(np.mean(x*x))
    parts = dict(setup=ms(setup-overall), context=ms(context-setup),
                 velocity=ms(velocity), spin=ms(spin), interaction=ms(residual))
    np.testing.assert_allclose(sum(parts.values()), y.var(), atol=1e-9)
    # Conditional means minimize squared loss on this balanced finite distribution.
    rmse = dict(fixed=float(np.sqrt(ms(y-context))),
                with_velocity=float(np.sqrt(ms(y-context-velocity))),
                with_spin=float(np.sqrt(ms(y-context-spin))))
    return dict(variance=parts, rmse=rmse, mean=float(overall),
                by_setup=setup.ravel().tolist())


def summarize(rows, mode):
    def field(k):
        return np.array([r[mode][k] for r in rows])
    y = field('y').reshape(4, 6, 6, 6)
    n, high = field('powers'), field('high')
    j = np.arange(24)
    actual = n[j, j%6, j%6]
    ref = actual[:, None, None]
    return dict(**decompose(y), mean_powers=float(n.sum(0).mean()),
                mean_high=float(high.sum(0).mean()), nominal=int(actual.sum()),
                neutral=int(field('neutral').sum()), very=int(field('very').sum()),
                neutral_gains=int((field('neutral')-actual).clip(min=0).sum()),
                neutral_loss=int((actual-field('neutral')).clip(min=0).sum()),
                neutral_drift=float(np.abs(field('flat')).mean()),
                actual_drift=float(np.abs(field('y')[j, j%6, j%6]).mean()),
                retained=[int(((actual >= k) & (n.min((1, 2)) >= k)).sum()) for k in (1, 2, 3)],
                gains=float((n-ref).clip(min=0).sum()/36),
                losses=float((ref-n).clip(min=0).sum()/36))


def main():
    files = [SOURCE, Path(__file__), ROOT/'PROTOCOL.md', sim.CPP, fork.CONTACT,
             *(Path(m.__file__) for m in (fork, tilt, grade, records))]
    data = json.loads(gzip.decompress(SOURCE.read_bytes()))['rows']
    results = {}
    probe = tilt.lateral_probe(fork.source())
    with patch.object(fork, 'source', return_value=probe), fork.runtime() as simulate:
        for k, rows in data.items():
            # Verify outgoing speed against the original independent episode recorder.
            driver = records.setup if k == '1736' else records.fresh
            paths = {m: [driver.ROOT/f'check-{g}.json' for g in range(4)] for m in ('prior', 'both')}
            if k == '1736':
                paths['both'] = [records.pilot.ROOT/f'check-{g}.json' for g in range(4)]
            result = [dict(seed=r['seed']) for r in rows]
            for m, sources in paths.items():
                files.extend(sources)
                for g, f in enumerate(sources):
                    history = rows[6*g:6*g+6]
                    check = json.loads(f.read_bytes())['rows'][:6]
                    for j, (r, obs) in enumerate(zip(history, check, strict=True)):
                        assert r['seed'] == obs['seed']
                        d = run(simulate, r, history, m)
                        target = obs[m]['calibration']['actual'][0]*1000
                        assert abs(d['y'][j][j]-target) < 1e-6
                        result[6*g+j][m] = d
            stats = {m: summarize(result, m) for m in paths}
            print(k, stats)
            results[k] = dict(rows=result, stats=stats)
    out = dict(data=results, cpu=score.past.job.base.cpu(), pins=grade.pins(files))
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(out, allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()
