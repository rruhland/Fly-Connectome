"""Revisit TT1418 with a shorter public forecast and identical internal tracking."""
from pathlib import Path
from unittest.mock import patch

from . import tt1419_bridge_audit as previous, tt1440_retained_rays as sensor
from .tt4_transfer_trial import _read, _write, _hash

play, pairs = previous.play, previous.pairs
rig, panel = play.rig, play.panel
ROOT = Path('artifacts/tt1441_retained_play')
PLAN = ROOT/'protocol.json'


def path(i):
    return ROOT/f'retained-{i:02}.json.gz'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    assert previous.report() == _read(play.ROOT/'summary.json')
    files = [Path(__file__), Path(sensor.__file__), Path(sensor.arc.__file__),
             Path(sensor.arc.planes.__file__), play.PLAN, play.ROOT/'summary.json', pairs.PLAN,
             pairs.ROOT/'summary.json', play.review.source.PUBLIC]
    _write(PLAN, dict(indices=pairs.INDICES, cap=pairs.CAP,
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Development after TT1418. Preserve TT1416 fitted crossings and ray history. '
        'Restore only the TT1371 output cutoff of 145 ms, returning the ordinary '
        'fallback after expiry. Same TT1348 posture, TT937 reset per start, 30 Hz '
        'wrist RGB, 60 Hz motor, corrected shared rig. Stop at arm fault or two '
        'paid returns. Compare all four games to both earlier trackers.'))


def checked():
    p = _read(PLAN)
    assert all(_hash(Path(f)) == v for f,v in p['pins'].items())
    assert p['indices'] == list(pairs.INDICES) and p['cap'] == pairs.CAP
    assert previous.report() == _read(play.ROOT/'summary.json')
    return pairs.checked()


def run():
    design()
    deck = checked()
    with rig.setup(3, 'common134') as (env, fit):
        hardware = rig.hardware(env[0])
        player = pairs.trial.practice.Look(_read(pairs.trial.practice.FIT)['pose'])
        with patch.object(panel.phase.L, 'WristOnly', sensor.RetainedRays):
            for i in pairs.INDICES:
                game = panel.play(env, fit, player, _read(pairs.START), deck, 'retained', i,
                                  pairs.CAP, 40.)
                _write(path(i), dict(game, protocol=_hash(PLAN), hardware=hardware))
                print(i, game['returns'], rig.cpu(), flush=True)


if __name__ == '__main__':
    run()
