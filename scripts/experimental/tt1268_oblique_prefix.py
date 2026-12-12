"""Compare revised RGB tracking against each archived TT1170 start's own motor."""
import sys
from pathlib import Path
from unittest.mock import patch

from . import tt1170_shared_streaks as source, tt1176_camera_review as check
from . import tt1266_oblique_pilot as pilot
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

ROOT = Path('artifacts/tt1268_oblique_prefix')
PLAN = ROOT/'protocol.json'
START = source.ROOT/'hybrid-start.json'
CAP = 3
task = pilot.task


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    files = [Path(__file__), Path(source.__file__), source.PLAN, pilot.PLAN, START,
             pilot.ROOT/'summary.json', *[source.path('hybrid', i) for i in range(source.N)]]
    _write(PLAN, dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        n=source.N, cap=CAP, method='Historical TT1170 paired prefixes. Use the old motor '
        'memory from immediately before each start, no carry between revised runs. '
        'Use TT1265 with both corrections unchanged. Archive all completed starts '
        'in deck order until all eight complete or 75 CPU seconds. Compare public '
        'return counts truncated at three for both players.'))


def path(i):
    return ROOT/f'oblique-{i:02}.json.gz'


def checked():
    for f in (PLAN, pilot.PLAN):
        assert all(_hash(Path(k)) == h for k, h in _read(f)['pins'].items())
    assert _read(PLAN)['n'] == source.N and _read(PLAN)['cap'] == CAP
    task.checked()
    return source.checked()['deck'], source.completed('hybrid')


def start(old, i):
    state = old[i-1]['end'] if i else _read(START)
    assert old[i]['before'] == digest_json(state)
    return state['table']


def run(core):
    deck, old = checked()
    assert not path(0).exists()
    with (task.setup(core, pilot.BASE) as (env, fit),
          patch.object(task.C.eye, 'WristVision', pilot.sensor.ObliqueVision),
          patch.object(task, 'CAP', CAP)):
        hardware = task.hardware(env[0])
        player = task.L.player.OnlinePlayer()
        memory = task.C.eye.Registration(_read(fit))
        for i in range(source.N):
            initial = start(old, i)
            player.restore(initial)
            assert player.checkpoint() == initial
            count, points = 0, []
            while True:
                with task.C.S.C.NEAR.local.partner.enabled([]):
                    row = task.point(env, deck, pilot.NEW, player, memory, i, len(points), count, 75.)
                points.append(row)
                count += row['score']
                if row['reason'] in ('cap', 'arm_fault'):
                    break
            assert memory.checkpoint() == _read(fit)
            _write(path(i), dict(protocol=_hash(PLAN), index=i, role=pilot.NEW, fit=_hash(fit),
                hardware=hardware, before=digest_json(initial), end=player.checkpoint(),
                returns=count, points=points))
            print(i, min(CAP, old[i]['returns']), count, task.cpu(), flush=True)


def review():
    deck, old = checked()
    control, changed, receipts = [], [], []
    for i in range(source.N):
        if not path(i).exists():
            assert not any(path(k).exists() for k in range(i+1, source.N))
            break
        game = _read(path(i))
        assert game['protocol'] == _hash(PLAN) and game['index'] == i and game['role'] == pilot.NEW
        assert game['fit'] == _hash(task.J.FIT)
        assert game['hardware'] == _read(task.path(pilot.BASE, 0))['hardware']
        state = start(old, i)
        assert game['before'] == digest_json(state) and state['rule'] == game['end']['rule']
        opening, _ = check.audit(game, deck, CAP)
        events = []
        for row in old[i]['points']:
            for event in row['events']:
                events.append(event)
                if event['kind'] == 'legal_return' and event['side'] == -1:
                    break
            else:
                continue
            break
        assert opening == check.digest(events)
        control.append(min(CAP, old[i]['returns']))
        changed.append(game['returns'])
        receipts.append(dict(launch=deck['assessment'][i]['id'], opening=opening, sha256=_hash(path(i))))
    return dict(protocol=_hash(PLAN), control=control, revised=changed, receipts=receipts,
                baseline=sum(control), total=sum(changed), cap=CAP)


if __name__ == '__main__':
    if sys.argv[1] == 'design':
        design()
    elif sys.argv[1] == 'run':
        try:
            run(4)
        except task.Limit:
            print('CPU boundary', task.cpu())
    elif sys.argv[1] == 'review':
        result = review()
        _write(ROOT/'summary.json', result)
        print(result)
