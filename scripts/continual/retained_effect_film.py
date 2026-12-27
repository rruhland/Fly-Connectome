"""CL1686. Recover exact shared-opening film prefixes for two simulation panels."""
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import opening_replication as replica, drop_timing as timing
from .contact_span import src, run, law, fork, ref

ROOT = Path('artifacts/cl1686_retained_effect')
CACHE = ROOT/'film.json.gz'
PANELS = {'shared': replica.actor, 'replica': replica}


def capture():
    files = [Path(__file__), ROOT/'PROTOCOL.md', timing.sim.CPP, timing.sim.FIT,
             timing.sim.CPP.with_suffix('.cjs'), fork.CONTACT,
             *(Path(m.__file__) for m in (timing, timing.ref, timing.sim, fork,
                replica, replica.actor, replica.active, replica.active.roster))]
    panels = {}
    with fork.runtime() as sim:
        for panel, source in PANELS.items():
            rows = []
            context = source.condition if panel == 'shared' else source.config
            with context(), patch.object(timing, 'play', replica.active):
                for g in range(4):
                    files.extend((source.ROOT/f'tree-{g}.json.gz', source.ROOT/f'cost-tree-{g}.json',
                                  source.ROOT/f'check-{g}.json'))
                    for r in timing.capture(g, 'tree'):
                        y = sim(r['params'], np.array(r['tape'])[None])[0]
                        a = np.array(r['expected']).reshape(-1, 5)
                        np.testing.assert_allclose(y[y[:, 3] > 0], a, atol=1.e-7, rtol=0)
                        rows.append(r)
                    print(panel, g, ref.job.cpu(), flush=True)
            assert len(rows) == 24
            panels[panel] = rows
    data = dict(panels=panels, cpu=ref.job.cpu(), pins=src.pins(files))
    with CACHE.open('xb') as f:
        f.write(gzip.compress(json.dumps(data, allow_nan=False).encode(), mtime=0))


def example(r, z, panel, w):
    if r['stop'] < len(r['tape']) or r['start'] is None:
        return run.example(r, z, panel, True, w)
    # One CL1684 recording is still active at the end. Preserve the actual
    # last image age instead of assuming the trace ends with an expired cue.
    assert not any(t['stopped'] for t in z['trace'])
    e = run.fit.fit.episode(r, z, panel, True)
    frames = z['trace'][16+r['start']:]
    x = np.zeros((len(frames), 35))
    for k, t in enumerate(frames):
        c, b = t['choice'], t['opening']
        x[k, :2] = t['rateReadout']['limit'], t['visionBound']['age']
        def raw(response):
            return run.fit.input_vector(c['originalH'], b['rise']/b['ratio'],
                np.full(3, response), c['ratio'], e['origin'], c['ratio'] != .55) @ w
        x[k, 2::11] = raw(.45)
        x[k, 3::11] = raw(.77) - x[k, 2::11]
    e.update(x=x, frames=frames)
    return e


def histories(files, panel):
    data = json.loads(gzip.decompress(CACHE.read_bytes()))
    assert src.pins(list(map(Path, data['pins']))) == data['pins']
    files.extend([Path(__file__), CACHE, run.BASE])
    w = np.array(json.loads(run.BASE.read_bytes())['models']['free']['w'])
    for g in range(4):
        path = PANELS[panel].ROOT/f'tree-{g}.json.gz'
        files.append(path)
        rows = json.loads(gzip.decompress(path.read_bytes()))[:-1]
        batch = []
        for r, z in zip(data['panels'][panel][6*g:6*g+6], rows, strict=True):
            assert (r['seed'], r['group'], r['offer']) == (z['seed'], g, z['offer'])
            e = example(r, z, panel, w)
            p = np.array(r['params'])
            e.update(p=[p], setup=law.calibration('constant', p[109], 2., 0.))
            batch.append(e)
        yield batch


if __name__ == '__main__':
    capture()
