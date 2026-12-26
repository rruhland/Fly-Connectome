"""Post-screen sensitivity analysis. Keep all indices fixed and fill the gaps in x speed."""
import json

import numpy as np

from . import spin_range as study
from pathlib import Path
from .spin_range import frozen, fork, support, cue, MENU


def series(row, entry, test, where):
    u, ids = study.tapes(row, entry)
    names = [(mode, role) for mode in study.MODES for role in ('original', 'common')]
    ix = [ids[mode][role][0] for mode, role in names]
    actions, remap = np.unique(u[ix], axis=0, return_inverse=True)
    span = np.arange(-40, 41)
    power, clearance = [], []
    p = np.array(row['params'])
    for speed in span:
        p[-4] = speed
        h = test(p, actions, limit=3)[:, 1]
        crossing = where(p, actions, limit=3)[:, 1]
        assert (crossing[:, 3] > 0).all()
        power.append((h[:, 0] > .05) & (h[:, 1] >= .045))
        clearance.append(1000 * (.076 - crossing[:, 2]))
    out = dict(seed=row['seed'], offer=entry['offer'])
    for (mode, role), k in zip(names, remap, strict=True):
        margin = np.asarray(clearance)[:, k]
        valid = np.asarray(power)[:, k]
        def extent(limit):
            # -1 means failure even at x = 0. Otherwise the largest centered
            # interval passing every tested integer on both signs.
            failures = abs(span[~valid | (margin < limit)])
            return int(failures.min()-1) if len(failures) else int(span.max())
        out[f'{mode}_{role}'] = dict(limit=extent(0.), limit5=extent(5.),
                                    worst_mm=float(margin.min()))
    return out


def run():
    roster = json.loads(MENU.read_text())
    assert cue.pins(map(Path, roster['pins'])) == roster['pins']
    results = {}
    with fork.runtime() as test, support.radii(fork) as where:
        for panel, entries in roster['panels'].items():
            results[panel] = [series(row, entry, test, where) for ((row, _), _), entry
                              in zip(frozen.inputs(panel), entries, strict=True)]
    return dict(rows=results, pins=cue.pins([MENU, Path(__file__), Path(study.__file__),
                                            Path(support.__file__), Path(frozen.__file__)]))


if __name__ == '__main__':
    print(json.dumps(run(), sort_keys=True, indent=1))
