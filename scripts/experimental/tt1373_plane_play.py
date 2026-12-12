"""Test TT1371 with and without the practiced waiting posture in simulation."""
from pathlib import Path
from unittest.mock import patch

from . import tt1372_plane_review as review
from .tt4_transfer_trial import _hash, _read, _write

source, tracker = review.source, review.tracker
trial, panel, rig = source.trial, source.panel, source.rig
ROOT = Path('artifacts/tt1373_plane_play')
PLAN = ROOT/'protocol.json'
CAP = 2
ROLES = ('practiced', 'ordinary')


def path(role, index):
    return ROOT/f'{role}-{index:02}.json.gz'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__), review.ROOT/'summary.json', Path(tracker.__file__),
             Path(panel.__file__), trial.PLAN, trial.practice.FIT, rig.J.FIT]
    files.extend(trial.path(i) for i in range(4))
    _write(PLAN, dict(roles=ROLES, cap=CAP,
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Historical development after grading TT1345 and TT1349. Change only '
        'the wrist flight readout in each matched pair. Original and TT1348 '
        'practiced poses with original TT1170 pregame memory per start. Restore '
        'independently, 30 Hz wrist-only RGB, same corrected shared setup, stop '
        'at two paid returns or arm fault. Four starts per pose.'))


def checked():
    plan = _read(PLAN)
    assert plan['cap'] == CAP and plan['roles'] == list(ROLES)
    for spec in (plan, _read(review.ROOT/'summary.json')):
        assert all(_hash(Path(f)) == h for f, h in spec['pins'].items())
    return trial.checked()[1]


def run():
    if not PLAN.exists():
        design()
    deck, old = checked()
    assert not path(ROLES[0], 0).exists()
    with rig.setup(0, 'common134') as (env, fit):
        hardware = rig.hardware(env[0])
        assert hardware['gap_m'] > .0025
        players = dict(practiced=trial.practice.Look(_read(trial.practice.FIT)['pose']),
                       ordinary=panel.phase.L.player.OnlinePlayer())
        with patch.object(panel.phase.L, 'WristOnly', tracker.WristPlanes):
            for i in range(4):
                for role in ROLES:
                    game = panel.play(env, fit, players[role], panel.initial(old, i), deck,
                                      role, i, CAP, 90.)
                    _write(path(role, i), dict(game, protocol=_hash(PLAN), hardware=hardware))
                    print(i, role, game['returns'], rig.cpu(), flush=True)


if __name__ == '__main__':
    run()
