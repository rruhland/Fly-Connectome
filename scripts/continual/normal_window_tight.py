"""CL1672. Independent tighter matching on the same candidate population."""
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from . import normal_window as motor, normal_window_audit as audit
from .normal_window import ROOT, timing, common, pins, cpu_time, fork

PAIRS = ROOT/'tight.json.gz'
GAIN = [(0., 0., .8), (0., 0., 1.2)]
original = motor.discrepancies


def tight(a, b):
    scalar = abs(a[..., :4]-b[..., :4])/[.001, .001, (1/600 + 1.e-10), .001]
    angle = np.linalg.norm(a[..., 4:]-b[..., 4:], axis=-1)/(2*np.sin(.05*motor.RAD/2))
    return np.maximum(scalar.max(-1), angle)


def choose(features, speeds, costs):
    with patch.object(motor, 'discrepancies', tight):
        return selector(features, speeds, costs)


selector = motor.choose


def pairs():
    files = [ROOT/'TIGHT.md', audit.CHOICES, Path(__file__), Path(motor.__file__)]
    reference = json.loads(gzip.decompress(audit.CHOICES.read_bytes()))
    cases = {(r['player'], r['seed']): r for r in motor.cases()}
    rows = []
    with motor.runtime() as observe, patch.object(motor, 'choose', choose):
        for old in reference['rows']:
            r = cases[old['mode'], old['seed']]
            x = motor.pool(r, old['i'], observe)
            for k in ('pitch', 'speed', 'features'):
                assert x[k][:3] == old[k][:3]
            assert x['n'] == old['n']
            rows.append(x)
            if len(rows)%20 == 0:
                print(len(rows), round(cpu_time(), 2), flush=True)
    with PAIRS.open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(rows=rows, pins=pins(files), cpu=cpu_time()),
                             allow_nan=False).encode(), mtime=0))
    return rows, cases


def challenge(observe, verify, r, a, original):
    u = audit.tapes(r, a)
    h, m = [], []
    for blend, recoil, scale in [(b, k, 1.) for b, k in audit.ARMS]+GAIN:
        p = audit.stress.plant(r['params'], blend, recoil)
        p[[130, 135]] *= scale
        for k in timing.TICKS:
            q = timing.desynchronize(p, k)
            v, _, data = observe(q, u, a['center'])
            if k == 0:
                np.testing.assert_array_equal(verify(q, u), motor.clean(v))
            h.append(v)
            m.append(data)
    h = np.stack(h).reshape(-1, 37, 3, 16, 5)
    m = np.stack(m).reshape(-1, 37, 3, 16, 10)
    out = audit.effects(h, m, r['deadline'], a['i'])
    np.testing.assert_array_equal(np.asarray(out['hits'])[0, :, 0], original['n'])
    out.update(mode=r['player'], seed=a['seed'], i=a['i'], group=r['group'], level=r['params'][109],
               contrast=a['speed'][4]-a['speed'][3], score=r['score'])
    return out


def main():
    choices, archive = pairs()
    prior = {(r['mode'], r['seed']):r for r in json.loads(gzip.decompress(audit.TIMING.read_bytes()))['rows']}
    results = []
    with motor.runtime() as observe, fork.runtime() as verify:
        for a in choices:
            key = (a['mode'], a['seed'])
            results.append(challenge(observe, verify, archive[key], a, prior[key]))
            if len(results)%30 == 0:
                print('replay', len(results), round(cpu_time(), 2), flush=True)
    files = [PAIRS, Path(__file__), Path(audit.__file__), Path(audit.stress.__file__)]
    with (ROOT/'tight_audit.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(rows=results, pins=pins(files), cpu=cpu_time()),
                             allow_nan=False, separators=(',', ':')).encode(), mtime=0))


if __name__ == '__main__':
    main()
