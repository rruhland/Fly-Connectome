"""Does registration from wrist targets transfer back to live table rallies?"""
from pathlib import Path
import sys
from unittest.mock import patch

if __name__ == '__main__':
    sys.setrecursionlimit(5000)

from . import tt1486_wrist_witness as witness, tt1960_wrist_registration as target
from .tt4_transfer_trial import _read, _write, _hash

G = witness.study
ROOT = Path('artifacts/tt2250_wrist_table')
PLAN = ROOT/'protocol.json'
FIT = ROOT/'wrist.json'


def path(i):
    return ROOT/f'game-{i}.json.gz'


def design():
    G.checked()
    ROOT.mkdir()
    _write(FIT, target.calibrate()['checkpoint'])
    assert _read(FIT) == _read(target.ROOT/'calibration.json')['checkpoint']
    files = [Path(__file__), FIT, G.PLAN, target.ROOT/'survey.json', target.ROOT/'wrist.npz',
             target.ROOT/'calibration.json', *[Path(m.__file__) for m in
             (target, target.baseline, target.audit, G, witness, witness.optical)]]
    files.extend(G.path('retained', i) for i in range(G.N))
    _write(PLAN, dict(pins={str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files},
        method='Replay the eight historical TT1485 assignments with the same TT1440 retained '
        'ray tracker, TT1348 stance, corrected 134 degree assembly and initial TT937 memory '
        'restored before each game. Replace the hybrid camera calibration with the TT1960 '
        'wrist-only fixture fit. No external frames. All starts, stop at arm fault or two '
        'paid legal returns. Compare first returns and totals to historical retained. '
        'Reissue actions, check RGB, reconstruct decisions. Development only.',
        gate='If at least six first returns and ten paid total, test uncapped carried games.'))


def checked():
    assert all(_hash(Path(k)) == v for k,v in _read(PLAN)['pins'].items())
    return G.checked()


def player():
    return G.pairs.trial.practice.Look(_read(G.pairs.trial.practice.FIT)['pose'])


def run(slot):
    slot = int(slot)
    deck = checked()
    with G.rig.setup(slot, 'common134') as (env, _):
        assert target.baseline.survey(env[4]) == _read(target.ROOT/'survey.json')
        hardware = G.rig.hardware(env[0])
        limits = [v.tolist() for v in env[5]]
        for i in range(slot,G.N,4):
            assert hardware == _read(G.path('retained',i))['hardware']
            with patch.object(G.panel.phase.L, 'WristOnly', G.TRACKERS['retained']):
                game = G.panel.play(env, FIT, player(), _read(G.pairs.START), deck,
                                    'retained', i, G.CAP, 120.)
            actor = player()
            actor.restore(_read(G.pairs.START))
            records = []
            for point in game['points']:
                record = witness.replay(env, FIT, point)
                witness.reconstruct(actor, record, point, limits)
                records.append(record)
            assert actor.checkpoint() == game['end']
            _write(path(i), dict(game, protocol=_hash(PLAN), hardware=hardware,
                                 records=records, limits=limits))
            print(i, game['returns'], G.rig.cpu(), flush=True)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
