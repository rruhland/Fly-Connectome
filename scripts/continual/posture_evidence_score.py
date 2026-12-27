"""CL1747. Sequential correction on archived measurements. No behavior claim."""
from pathlib import Path
import json
from statistics import median
from time import process_time

import numpy as np

from . import posture_evidence as model, adaptive_level as prior, mixed_timing as mixed
from .adaptive_level_score import read, src

ROOT = Path('artifacts/cl1747_posture_evidence')
MODES = ('none', 'absolute', 'drift', 'unit', 'once', 'learn', 'reverse')
QUANTUM = 3*360/4096


def target(value):
    return QUANTUM*model.clip(np.floor(-value/QUANTUM+.5), 18)


def sequence(rows):
    states = {k: model.Alignment(k) for k in MODES[3:]}
    drift = prior.Level('adapt')
    absolute = []
    prev = 0.
    results = []
    for j, r in enumerate(rows):
        if r['level'] is None:
            continue
        anchor = r['cue']['estimate']
        delta = median(absolute)-anchor if absolute else 0.
        prev = model.clip(prev+model.clip(delta-prev, .8), 1.5)
        proposals = {k: state.read(anchor) for k, state in states.items()}
        shifts = [0., prev, drift.shift, *[proposals[k]['shift'] for k in MODES[3:]]]
        # Release the previously withheld evaluation labels and next receipts.
        prep = r['prefix']['prep'][-1]
        x = model.evidence(r['detections'], r['leveling'], prep['issued'][1:4],
                           prep['encoder'][1:4], anchor)
        tilt = r['angle']+x['encoder']
        denom = x['command']
        gain = x['encoder']/denom if abs(denom) >= QUANTUM else 1.
        assert abs(denom-target(anchor)) < 1e-9
        effect = np.array([gain*(target(anchor+s)-denom) for s in shifts])
        results.append(dict(seed=r['seed'], offer=r['offer'], source=x, angle=r['angle'],
                       changed=j > 0 and r['angle'] != rows[j-1]['angle'],
                       tilt=tilt, shift=shifts, effect=effect.tolist(), estimates=proposals,
                       error=abs(tilt+effect).tolist()))
        for state in states.values():
            state.update(x)
        if x['vertical'] is not None and x['blade'] is not None:
            absolute.append(x['blade']-x['vertical']-x['encoder'])
        drift.update(prior.arc.from_trace(r)[0])
    return results


def report(rows):
    def stats(part):
        if not part:
            return None
        e = np.array([r['error'] for r in part])
        return dict(n=len(e), mae=e.mean(0).tolist(), wins=(e < e[:, :1]).sum(0).tolist(),
                    losses=(e > e[:, :1]).sum(0).tolist(), max=e.max(0).tolist())
    later = [r for g in rows for r in g[1:]]
    return dict(later=stats(later), switch=stats([r for r in later if r['changed']]),
                quiet=stats([r for r in later if abs(r['tilt']) < .5]),
                groups=[stats(g[1:]) for g in rows])


def main():
    files = [ROOT/'PROTOCOL.md', Path(__file__), prior.FIT,
             *[Path(m.__file__) for m in (model, model.resting_pitch, prior, prior.arc)]]
    data = {}
    for k, paths in [('earlier', [prior.path(g, 'prior') for g in range(4)]),
                     ('mixed', [mixed.path(g, 'prior') for g in range(4)]),
                     *((str(i), sorted(ROOT.parent.glob(f'cl{i}_*/vision/local/part-*.json.gz')))
                       for i in (1420, 1421))]:
        assert len(paths) == 4
        files.extend(paths)
        groups = [sequence(read(p)) for p in paths]
        spec = report(groups)
        data[k] = dict(stats=spec, groups=groups)
        print(k, spec['later'], spec['switch'])
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(modes=MODES, data=data, pins=src.pins(files), cpu=process_time()),
                  f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
