"""CL951. Recover both applied changes in each 30 Hz interval."""
from pathlib import Path
import json
import sys
from unittest.mock import patch

import numpy as np

from . import phase_transfer as table

ROOT = Path('artifacts/cl951_table_receipts')
SCRIPT = Path(__file__).with_suffix('.cjs')
PRIOR = ROOT/'prior.json'


def current(point):
    # CL819 stores each slot's entire history contiguously.
    slots = table.point_rows(point).x[:, :, [0, 8]]
    ref = np.asarray([o[3][1:4] for o in point['obs']])
    np.testing.assert_allclose(slots.sum(2), np.rad2deg(np.diff(ref[::2], axis=0)), atol=1.e-11, rtol=0.)
    return slots


def train():
    from . import motion_prior as old
    games = old.sim.play.read(table.DONOR)['games']
    points = [current(p).sum(2) for g in games for p in g['points']]
    return dict(points=len(points), samples=sum(map(len, points)), lags=old.moments(points).tolist())


def run(index):
    from . import table_rhythm as trial, table_rhythm_score as score
    with patch.multiple(trial, ROOT=ROOT, SCRIPT=SCRIPT), patch.multiple(score, ROOT=ROOT), \
            patch.multiple(trial.motion_prior, PRIOR=PRIOR, train=train):
        if index == 'score':
            score.main()
            output = ROOT/'results.json'
            result = json.loads(output.read_text())
            for path in (Path(__file__), Path(trial.__file__), Path(score.__file__), Path(table.__file__)):
                result['pins'][str(path.resolve().relative_to(Path.cwd()))] = trial.audit.digest(path)
            output.write_text(json.dumps(result, allow_nan=False)+'\n')
        elif index == 'prior':
            PRIOR.write_text(json.dumps(train(), allow_nan=False)+'\n')
        else:
            trial.trial(int(index))


if __name__ == '__main__':
    run(sys.argv[1])
