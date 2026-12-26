"""CL1567. Mechanical dependence of the sole hindsight rescue."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import lift_opportunity as test
from .lift_opportunity import ROOT, source, pitch, joint, body, store, law, active, fork, contact


def main():
    previous = ROOT/'opportunity.json'
    prior = json.loads(previous.read_bytes())
    files = [Path(k) for k in prior['pins']]
    assert store.pins(files) == prior['pins']
    files.extend([Path(__file__), ROOT/'SENSITIVITY.md', previous])
    gain, = [r for e in prior['events'].values() for r in e['records'] if r['gained']]
    assert gain['seed'] == 155501 and gain['panel'] == 'constant'
    rows = json.loads(gzip.decompress((source.ROOT/'part-0.json.gz').read_bytes()))['rows']
    r = next(z for z in rows if z['history'] == 'constant' and z['player'] == 'zero')
    z = json.loads(gzip.decompress(active.path(0, 'constant', 'zero').read_bytes()))[0]
    assert r['seed'] == z['seed'] == gain['seed']
    model = json.loads(pitch.BASE.read_bytes())
    follow = json.loads(pitch.FOLLOW.read_bytes())['w']
    u = np.stack([test.live(r, z['trace'][16:], gain['cut'], k, joint.Session('instant'), model, follow)
                  for k in [0, gain['best_target']]])
    np.testing.assert_array_equal(u[0], r['tape'])
    scenarios = []
    with law.runtime(fork) as replay:
        for rigid in (False, True):
            for factor in (1, 0, -1):
                p = np.array(r['params'])
                p[106] *= factor
                if rigid:
                    p[[130, 135]] = 0.
                hits = replay(p, u, law.calibration('constant', .62, 2., 0.))
                if not rigid and factor == 1:
                    np.testing.assert_allclose(hits[:, :4], gain['active_contacts'][:2], atol=1e-9, rtol=0)
                counts = contact.counts(hits[None], r['deadline'])[0].tolist()
                scenarios.append(dict(rigid=rigid, sign=factor, runs=counts, contacts=hits[:, :4].tolist()))
                print(rigid, factor, counts, np.round(hits[:, 2, :2]*1000, 2))
    delta = u[1]-u[0]
    print(delta[gain['cut']:gain['cut']+9])
    with (ROOT/'sensitivity.json').open('x') as f:
        json.dump(dict(cut=gain['cut'], delta=delta.tolist(), scenarios=scenarios,
                       pins=store.pins(files), cpu=body.cpu_time()), f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
