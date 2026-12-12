"""Prospective wrist-only comparison of ray retention and output expiry."""
from pathlib import Path
from unittest.mock import patch

from . import tt1126_wrist_fresh as registry, tt1441_retained_play as previous
from .tt4_transfer_trial import _hash, _read, _write

panel, rig, pairs = previous.panel, previous.rig, previous.pairs
sensor = previous.sensor
ROOT = Path('artifacts/tt1485_wrist_transfer')
PLAN = ROOT/'protocol.json'
N, SEED, CAP = 8, 14851212, 2
TRACKERS = dict(planes=sensor.arc.planes.WristPlanes, bridge=sensor.arc.OccludedArc,
                retained=sensor.RetainedRays)


def path(role, i):
    return ROOT/f'{role}-{i:02}.json.gz'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    previous.checked()
    with patch.multiple(registry, ROOT=ROOT, SEED=SEED, N=N):
        deck, count, sources = registry.allocate()
    _write(ROOT/'sources.json.gz', sources)
    hashes = set(deck['fingerprints'].values())
    assert len(hashes) == N+16 and len(deck['assessment']) == N
    for f in (registry.PLAN, registry.T.PLAN, panel.source.PLAN,
              Path('artifacts/tt1290_oblique_streaks/protocol.json'),
              Path('artifacts/tt1451_sweep_games/protocol.json')):
        assert sources[str(f)] == _hash(f)
        assert hashes.isdisjoint(_read(f)['deck']['fingerprints'].values())
    files = [Path(m.__file__) for m in (sensor, sensor.arc, sensor.arc.planes, registry,
             registry.C.source.J.F.F.A.roster, panel, rig, pairs.trial.practice, panel.phase.L,
             panel.phase.L.player, registry.T.match)]
    files.extend([Path(__file__), ROOT/'sources.json.gz', previous.PLAN, previous.ROOT/'summary.json',
                  pairs.trial.practice.FIT, pairs.START, rig.J.FIT, panel.C.OPTIC])
    _write(PLAN, dict(feed_sha256=_hash(registry.T.match.motor.G.FEEDS), seed=SEED, deck=deck, allocator_files=count, roles=list(TRACKERS), cap=CAP,
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Eight new TT478 measured assignments with TT1126 exclusions. Corrected TT1057 '
        'shared assembly, TT1110 registration, TT1348 practiced waiting pose. Independent '
        'live TT1371, TT1416 and TT1440 wrist players, same TT937 motor reset for each game, '
        '30 Hz wrist RGB, 60 Hz encoders and joint commands, public scores. No serve credit, '
        'continue partner losses to arm fault or two paid legal returns. Report all outcomes '
        'and paired first flights. On each TT1440 motion replay the three optical readouts '
        'on identical observations. Verify the TT1440 native commands and optical inputs. '
        'No parameter changes or additional starts. Development only.',
        comparison='Primary motor contrast TT1440 versus TT1416. Report first command '
        'divergences, paired scores, both censored and complete games. Independent TT1371 '
        'control for ray retention. Compare common estimates and report total availability '
        'and stale outputs with fallback distinguished from missing estimates.'))
    print('sealed', count, _hash(PLAN), flush=True)


def checked():
    p = _read(PLAN)
    assert p["feed_sha256"] == _hash(registry.T.match.motor.G.FEEDS)
    assert p['roles'] == list(TRACKERS) and p['cap'] == CAP and p['seed'] == SEED
    assert all(_hash(Path(f)) == h for f,h in p['pins'].items())
    assert all(c['exposure'] == ('compact' if i%2 == 0 else 'lateral')
               for i,c in enumerate(p['deck']['assessment']))
    return p['deck']


def run():
    design()
    deck = checked()
    with rig.setup(2, 'common134') as (env, fit):
        hardware = rig.hardware(env[0])
        assert hardware['gap_m'] > .0025
        player = pairs.trial.practice.Look(_read(pairs.trial.practice.FIT)['pose'])
        for i in range(N):
            for role, tracker in TRACKERS.items():
                with patch.object(panel.phase.L, 'WristOnly', tracker):
                    game = panel.play(env, fit, player, _read(pairs.START), deck, role, i, CAP, 92.)
                _write(path(role,i), dict(game, protocol=_hash(PLAN), hardware=hardware))
                print(i, role, game['returns'], rig.cpu(), flush=True)


if __name__ == '__main__':
    run()
