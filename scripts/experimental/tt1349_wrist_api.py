"""Use the practiced wrist-only pose with the existing shared player API."""
from pathlib import Path

from . import tt1349_wrist_trial as trial
from .tt4_transfer_trial import _read, _write, _hash

panel, rig = trial.panel, trial.rig
practice = trial.practice
CHECK = trial.ROOT/'visibility.json'


class CameraPlayer(panel.active.so101_shared_camera.CameraPlayer):
    """Original TT1170 table and bounce routines with TT1348 wrist-only preparation."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.left is None:
            self.table = practice.Look(_read(practice.FIT)['pose'], self.table.checkpoint())


def verify():
    p, (deck, _) = trial.checked()
    fit = _read(practice.FIT)
    # Repeat the original pose and the two tied candidates from the timed-out job.
    indices = [0] + [i for i, key in enumerate(fit['keys'][:len(trial.PREFIX)])
                     if key[:2] == max(fit['keys'])[:2]]
    rows = []
    with rig.setup(0, 'common134') as (env, _):
        for i in indices:
            row, observed = trial.test_pose(env, deck, p['poses'][i], p['ticks'])
            assert list(observed) == fit['keys'][i]
            rows.append(dict(index=i, **row))
            print(i, observed, rig.cpu(), flush=True)
    _write(CHECK, dict(script=_hash(Path(__file__)), fit=_hash(practice.FIT), rows=rows))


if __name__ == '__main__':
    verify()
