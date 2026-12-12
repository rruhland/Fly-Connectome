"""Exercise the public TT1265 CameraPlayer API on a recovery and a regression."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import tt1266_oblique_pilot as trial
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

ROOT = trial.ROOT
C, task, W = trial.C, trial.task, trial.switch.W


def repeat(player, env, point):
    a, renderer, _, _, _, (stride, low, high) = env
    player.begin('table')
    a.launch(point['shot'], card=point['card'])
    a.partner.reset(seed=point['card']['seed'])
    ref = np.asarray(_read(C.S.C.NEAR.source.PLAN)['ready'])
    rgb = sha256()
    for t, expected in enumerate(point['actions']):
        if not t % 16 and task.cpu() >= 22:
            raise TimeoutError('Replay CPU limit')
        frames = None
        if not t % 2:
            frames = C.capture(renderer)
            for frame in frames.values():
                rgb.update(frame.tobytes())
        action = player.step(frames, a.joints.copy(), ref)
        assert action.tolist() == expected
        end, cap, info = C.O.advance(a, action)
        assert not cap and (not end or t + 1 == len(point['actions']))
        ref = np.clip(ref + stride * action, low, high)
        for event in info['events']:
            if event['kind'] == 'legal_return':
                player.on_return(int(event['side']))
    if point['reason'] == 'arm_fault':
        player.on_arm_failure()
    assert rgb.hexdigest() == point['rgb']
    assert digest_json(a.events) == digest_json(point['events'])
    assert digest_json(a.point_placements()) == point['placements']
    return dict(controls=t+1, rgb=rgb.hexdigest(), events=digest_json(a.events))


def run():
    summary = _read(ROOT/'summary.json')
    games = []
    with task.setup(4, trial.BASE) as (env, fit):
        # Table mode only. The dormant bounce controller needs no second court.
        player = trial.sensor.CameraPlayer(env[4], env[5], W.CENTER, W.RISE, left=env[3].fixed['left'])
        player.table.restore(_read(ROOT/'oblique-03.json.gz')['end'])
        bounce = player.bounce.state()
        for i in (4, 5):
            source = ROOT/f'oblique-{i:02}.json.gz'
            game = _read(source)
            assert _hash(source) == summary['records'][trial.NEW]['tapes'][i]
            assert digest_json(player.table.checkpoint()) == game['before']
            with C.S.C.NEAR.local.partner.enabled([]):
                checks = [repeat(player, env, pt) for pt in game['points']]
            assert player.table.checkpoint() == game['end']
            assert player.calibration.checkpoint() == _read(fit) and player.bounce.state() == bounce
            games.append(dict(index=i, source=_hash(source), checks=checks))
            print(i, checks, task.cpu(), flush=True)
    _write(ROOT/'api.json', dict(script=_hash(Path(__file__)), summary=_hash(ROOT/'summary.json'),
                                 games=games))


if __name__ == '__main__':
    run()
