"""CL875. Table-only scalar confidence vs the earlier horizon-wise transfer."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import precision_return as earlier

ROOT = Path('artifacts/cl875_plain_update')
ROLES = ('uniform', 'fixed', 'baseline', 'frozen')
ORIGINAL = earlier.source.table.ORIGINAL
N = 8
OFFSET = 16


def prior(role, original, state=None):
    if role == 'uniform':
        return earlier.priors(state, original)['uniform']
    if role not in ROLES:
        raise ValueError(role)
    g, b = map(np.asarray, original['roles']['baseline'])
    coef = np.linalg.solve(g, b[..., None])[..., 0]
    if role == 'fixed':
        a = g + np.diag([0., .5, .5, 0., .5, .5, 0., 0.])
        b = b + ((a-g) @ coef[..., None])[..., 0]
        g = a
    return coef, g, b


def run(slot):
    from . import follow_games as live, available_cue as guard
    from .second_encounter import worker, digest
    assert slot in range(8)
    deck_for, check = live.game.deck_for, live.check

    def panel(files):
        deck = deck_for(files)
        return dict(deck, assessment=deck['assessment'][OFFSET:OFFSET+N])

    def subset(arm, data, deck, ready):
        assert len(deck['assessment']) == 24
        check(arm, data, dict(deck, assessment=deck['assessment'][16:24]), ready)

    class Rally(live.Rally):
        def __init__(self, role, train, files):
            super().__init__('frozen' if role == 'frozen' else 'carry', train, files)
            files.update((ORIGINAL, Path(__file__), Path(guard.__file__), Path(guard.cue.__file__),
                          Path(guard.cam.__file__)))
            state = None
            if role == 'uniform':
                files.update((earlier.source.STATE, Path(earlier.__file__), Path(earlier.source.__file__)))
                state = worker._read(earlier.source.STATE)
                assert all(digest(p) == v for p, v in state['pins'].items())
            self.player.model.prior = prior(role, worker._read(ORIGINAL), state)

    with (patch.object(guard.cue, 'eligible', guard.available),
          patch.object(live.game, 'deck_for', panel),
          patch.multiple(live, ROOT=ROOT, ROLES=ROLES, Rally=Rally, N=N, check=subset),
          live.context()):
        (live.game.run if slot < 4 else live.replay.run)(slot % 4)


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
