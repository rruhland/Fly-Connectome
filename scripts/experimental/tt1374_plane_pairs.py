"""Different historical launches for paired wrist-only play with a fixed waiting pose."""
from pathlib import Path
from unittest.mock import patch

from . import tt1373_plane_play as pilot
from .tt4_transfer_trial import _hash, _read, _write

trial, panel, rig = pilot.trial, pilot.panel, pilot.rig
ROOT = Path('artifacts/tt1374_plane_pairs')
PLAN = ROOT/'protocol.json'
ROLES = ('look', 'planes')
INDICES = (4, 5, 6, 7)
CAP = 2
START = panel.phase.L.player.DEFAULT


def path(role, i):
    return ROOT/f'{role}-{i:02}.json.gz'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__), START, rig.T.PLAN, pilot.PLAN, Path(pilot.tracker.__file__),
             Path(trial.practice.__file__), trial.practice.FIT, rig.J.FIT, panel.C.OPTIC]
    files.extend(pilot.path(k, i) for i in range(4) for k in pilot.ROLES)
    _write(PLAN, dict(roles=ROLES, cap=CAP, indices=INDICES,
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='After the TT1373 pilot use historical TT1054 assignments 5 through 8 '
        'with the TT1348 practiced pose. Restore the same TT937 motor before each '
        'game and accept public updates within it. TT1057 corrected shared assembly, '
        'TT1110 learned calibration, 30 Hz wrist RGB, 60 Hz controls. Compare original '
        'wrist vision and TT1371. No serve credit, continue partner misses, stop '
        'at two legal returns (censored) or real arm fault (complete). Recount '
        'events and grade common available estimates on identical first approaches.'))
    print('sealed', _hash(PLAN), flush=True)


def checked():
    pilot.checked()
    p = _read(PLAN)
    assert p['roles'] == list(ROLES) and p['indices'] == list(INDICES) and p['cap'] == CAP
    assert all(_hash(Path(f)) == h for f, h in p['pins'].items())
    return _read(rig.T.PLAN)['deck']


def run():
    deck = checked()
    assert not path(ROLES[0], INDICES[0]).exists()
    with rig.setup(0, 'common134') as (env, fit):
        hardware = rig.hardware(env[0])
        assert hardware['gap_m'] > .0025
        player = trial.practice.Look(_read(trial.practice.FIT)['pose'])
        for i in INDICES:
            for role in ROLES:
                vision = pilot.tracker.WristPlanes if role == 'planes' else panel.phase.L.WristOnly
                with patch.object(panel.phase.L, 'WristOnly', vision):
                    game = panel.play(env, fit, player, _read(START), deck, role, i, CAP, 70.)
                _write(path(role, i), dict(game, protocol=_hash(PLAN), hardware=hardware))
                print(i, role, game['returns'], game['points'][-1]['reason'], rig.cpu(), flush=True)


if __name__ == '__main__':
    design()
    run()
