import numpy as np
import pytest

from scripts.experimental import tt1445_launch_error as trial
from scripts.experimental.tt4_transfer_trial import _read


@pytest.mark.parametrize("departure, sign", [(1.8, 1), (1.25, -1)])
def test_optical_update_direction(departure, sign):
    player = trial.Launch([np.ones(6)]*3, [0., 0., 1.], .12)
    player.t = 6
    player.before = (-1.6, None, 0)
    player.memory = [[0., 0., 1.]]
    player.h = [[i, 0., 0., 1.026+departure*(i/60)-.5*player.g*(i/60)**2]
                for i in range(1, 7)]
    prior = player.state()
    player.adapt()
    assert player.hits[0][1] == pytest.approx(departure)
    assert sign*(player.e-prior['e']) > 0
    assert player.trials == 1 and player.before is None
    assert player.g == prior['g'] and player.bias.tolist() == prior['bias']


def test_early_release_comparison():
    result = trial.analyze()
    assert result == _read(trial.ROOT/'summary.json')
    assert len(result['rows']) == len(_read(trial.PLAN)['jobs'])
    assert set(result['average_mm']) == set(trial.SOURCES)
    for r in result['rows']:
        assert all(len(v)==4 for v in r['errors_mm'])
