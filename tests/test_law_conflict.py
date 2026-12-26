"""Check permissions, power and results directly from saved trajectories."""
import json

import numpy as np
import pytest

from scripts.continual import law_conflict as study


def test_rank_prefers_joint_success_to_only_one_law():
    # two laws, one stress, two trajectories
    h = np.zeros((2, 1, 2, 4, 7))
    h[:, :, :, 1:3, :4] = [.2, .06, .02, .5]
    h[1, :, 0, 1, 1] = .044
    h[0, :, 1, 2, 1] = .044
    u = np.zeros((2, 12, 5))
    score = study.rank(h, u, np.array([1, 2]), 1., 2, 9)
    assert score[1] > score[0]


@pytest.mark.parametrize('filename', ['results.json', 'followup.json'])
def test_tapes_keep_permission_and_runs(filename):
    inputs = json.loads(study.PREFIX.read_bytes())['panels']['CL1508']['rows']
    archived = json.loads((study.prior.ROOT/'results.json').read_bytes())['rows']
    selected = json.loads((study.ROOT/filename).read_bytes())['rows']
    assert [a['seed'] for a in selected] == [150219, 150220, 150221]
    for row in selected:
        r = next(a for a in inputs if a['seed'] == row['seed'])
        base = next(a for a in archived if a['seed'] == row['seed'])
        follow = filename == 'followup.json'
        original = np.array(base['commands'][3 if follow else 0])
        for i, u in enumerate(np.array(row['tapes'])):
            boundary = r['start'] if follow and i else r['early']
            np.testing.assert_array_equal(original[:boundary], u[:boundary])
            study.prior.check(r, u, 'free')
        for panel in row['outcomes'].values():
            h = np.asarray(panel['hits'])
            active = ((h[..., 1:, 3] < base['deadline']) & (h[..., 1:, 3] > 0) &
                      (h[..., 1:, 0] > .050) & (h[..., 1:, 1] >= .045))
            count = np.cumprod(active, axis=-1).sum(axis=-1)
            np.testing.assert_array_equal(count, np.asarray(panel['runs'])[:, :, -count.shape[-1]:])
            np.testing.assert_array_equal(count.min(axis=1).T, panel['robust'][-count.shape[-1]:])
