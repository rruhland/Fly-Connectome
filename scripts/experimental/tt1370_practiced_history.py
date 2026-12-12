"""Reissue the TT1349 commands to recover calibrated wrist-only observations."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import tt1349_wrist_trial as trial
from .tt4_transfer_trial import _hash, _read, _write

panel, rig = trial.panel, trial.rig
history = panel.history
ROOT = Path('artifacts/tt1370_practiced_history')
PUBLIC = ROOT/'observations.json.gz'


def capture(env, fit, point):
    arena, _, _, _, nominal, _ = env
    lens = history.capture.L.WristOnly(nominal, panel.C.eye.Registration(_read(fit)))
    rgb, packets = sha256(), []
    with panel.C.S.C.NEAR.local.partner.enabled([]):
        arena.launch(point['shot'], card=point['card'])
        arena.partner.reset(seed=point['card']['seed'])
        for t, action in enumerate(point['actions']):
            q = arena.joints.copy()
            if t % 2 == 0:
                frame = arena.render_wrist()
                rgb.update(frame.tobytes())
                packets.append(history.capture.packet(lens.at(q), frame))
            assert np.array_equal(np.r_[arena.ball, arena.velocity], point['trace'][t]['evaluation'])
            end, truncated, _ = panel.C.O.advance(arena, action)
            assert not truncated and end == (t + 1 == len(point['actions']))
        assert point['rgb'] == rgb.hexdigest(), (point['rgb'], rgb.hexdigest())
        assert panel.digest_json(point['events']) == panel.digest_json(arena.events)
    return dict(rgb=rgb.hexdigest(), packets=packets)


def run():
    ROOT.mkdir(exist_ok=True)
    trial.checked()
    games = []
    with rig.setup(0, 'common134') as (env, fit):
        for i in range(4):
            game = _read(trial.path(i))
            assert game['fit'] == _hash(fit) and game['protocol'] == _hash(trial.PLAN)
            points = [capture(env, fit, point) for point in game['points']]
            games.append(dict(index=i, source=_hash(trial.path(i)), points=points))
            print(i, rig.cpu(), flush=True)
    _write(PUBLIC, dict(code=_hash(Path(__file__)), games=games))


if __name__ == '__main__':
    run()
