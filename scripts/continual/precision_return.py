"""CL874. Preserve table predictions exactly and change the rate of subsequent learning."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import equal_action as source

ROOT = Path('artifacts/cl874_precision_return')
ROLES = ('precision', 'uniform', 'baseline', 'frozen')
OFFSET = 8
N = 8


def priors(state, original):
    g, b = map(np.asarray, original['roles']['baseline'])
    coef = np.linalg.solve(g, b[..., None])[..., 0]
    priors = dict(baseline=(coef, g, b), frozen=(coef, g, b))
    for k, role in [('precision', 'precision'), ('uniform', 'isotropic')]:
        a = np.asarray(state['roles'][role][0])
        y = b + ((a-g) @ coef[..., None])[..., 0]
        if k == 'precision':
            np.testing.assert_allclose(y, state['roles'][role][1], atol=1.e-12, rtol=1.e-12)
            y = np.asarray(state['roles'][role][1])
        np.testing.assert_allclose(np.linalg.solve(a, y[..., None])[..., 0], coef, atol=1.e-10)
        priors[k] = (coef, a, y)
    return priors


def run(slot):
    from . import follow_games as live, available_cue as guard
    from .second_encounter import worker, digest
    assert slot in range(2*len(ROLES))
    deck_for = live.game.deck_for

    def panel(files):
        deck = deck_for(files)
        return dict(deck, assessment=deck['assessment'][OFFSET:OFFSET+N])

    class Rally(live.Rally):
        def __init__(self, role, train, files):
            super().__init__('frozen' if role == 'frozen' else 'carry', train, files)
            files.update((source.STATE, source.table.ORIGINAL, Path(__file__), Path(source.__file__),
                          Path(guard.__file__), Path(guard.cue.__file__), Path(guard.cam.__file__)))
            state = worker._read(source.STATE)
            assert all(digest(p) == v for p, v in state['pins'].items())
            self.player.model.prior = priors(state, worker._read(source.table.ORIGINAL))[role]

    with (patch.object(guard.cue, 'eligible', guard.available),
          patch.object(live.game, 'deck_for', panel),
          patch.multiple(live, ROOT=ROOT, ROLES=ROLES, Rally=Rally, N=N), live.context()):
        (live.game.run if slot < 4 else live.replay.run)(slot % 4)


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
