"""Finish TT1348 visibility practice and play its selected posture on TT1170."""
from pathlib import Path

from . import tt1348_ready_practice as practice
from .tt4_transfer_trial import _hash, _read, _write

panel, rig = practice.panel, practice.rig
ROOT = Path('artifacts/tt1349_wrist_trial')
PLAN = ROOT/'protocol.json'
CAP = 2
# Minimum and total sight counts transcribed from the first process's stdout.
# Its CPU guard stopped before pose 12. Full rerender is available with 'verify'.
PREFIX = [(1, 38), (1, 39), (10, 48), (0, 11), (12, 51), (1, 33), (3, 41),
          (12, 51), (1, 22), (0, 13), (0, 38)]


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    _write(PLAN, dict(practice=_hash(practice.PLAN), script=_hash(Path(__file__)), cap=CAP,
        prefix=PREFIX, method='Resume TT1348 after its CPU guard. Preserve printed '
        'visibility scores for poses 1 to 11, finish poses 12 to 14 and rerender '
        'the winner for verification. Freeze that posture and run TT1170 four '
        'historical starts using each original motor memory and wrist tracker. '
        'Two legal return cutoff, original four controls all ended before two.'))


def path(i):
    return ROOT/f'look-{i:02}.json.gz'


def checked():
    p = _read(PLAN)
    assert p['script'] == _hash(Path(__file__)) and p['practice'] == _hash(practice.PLAN)
    return practice.checked(), panel.checked()


def test_pose(env, deck, pose, ticks):
    row = dict(pose=pose, areas=[practice.practice(env, deck, i, pose, ticks) for i in range(4)])
    return row, practice.key(row)


def run(verify):
    if not PLAN.exists():
        design()
    p, (deck, old) = checked()
    with rig.setup(0, 'common134') as (env, fit):
        if verify:
            record = _read(practice.FIT)
            for pose, key in zip(p['poses'], record['keys'], strict=True):
                _, observed = test_pose(env, deck, pose, p['ticks'])
                assert list(observed) == key
                print(pose, key, flush=True)
            return
        assert not practice.FIT.exists()
        keys, logs = [], []
        for i, pose in enumerate(p['poses']):
            if i < len(PREFIX):
                key = (*PREFIX[i], practice.key(dict(areas=[[0]], pose=pose))[2])
            else:
                row, key = test_pose(env, deck, pose, p['ticks'])
                logs.append(row)
                print(i, pose, key, rig.cpu(), flush=True)
            keys.append(key)
        idx = keys.index(max(keys))
        pose = p['poses'][idx]
        winner, key = test_pose(env, deck, pose, p['ticks'])
        assert key == keys[idx]
        _write(practice.FIT, dict(protocol=_hash(PLAN), pose=pose, keys=keys, logs=logs, winner=winner))
        print('winner', pose, key, rig.cpu(), flush=True)
        player = practice.Look(pose)
        hardware = rig.hardware(env[0])
        for i in range(4):
            game = panel.play(env, fit, player, panel.initial(old, i), deck, 'look', i, CAP, 54.)
            _write(path(i), dict(game, protocol=_hash(PLAN), pose=_hash(practice.FIT), hardware=hardware))
            print(i, game['returns'], rig.cpu(), flush=True)


if __name__ == '__main__':
    import sys
    run(sys.argv[1] == 'verify')
