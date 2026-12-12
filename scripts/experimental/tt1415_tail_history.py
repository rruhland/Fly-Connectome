"""Recover TT1374 first-delivery wrist packets independently of native grades."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import tt1374_plane_pairs as pairs
from .tt4_transfer_trial import _hash, _read, _write

panel, rig = pairs.panel, pairs.rig
ROOT = Path('artifacts/tt1415_tail_history')
PUBLIC = ROOT/'observations.json.gz'


def capture(env, fit, point):
    a, _, _, _, nominal, _ = env
    lens = pairs.pilot.tracker.prior.WristOnly(nominal, panel.C.eye.Registration(_read(fit)))
    rgb, packets, fallback = sha256(), [], []
    with panel.C.S.C.NEAR.local.partner.enabled([]):
        a.launch(point['shot'], card=point['card'])
        a.partner.reset(seed=point['card']['seed'])
        for t, action in enumerate(point['actions']):
            frame = None
            if not t % 2:
                frame = a.render_wrist()
                rgb.update(frame.tobytes())
                packets.append(panel.history.capture.packet(lens.at(a.joints.copy()), frame))
            x = lens.step(t, frame, a.joints.copy())
            fallback.append(None if x is None else x.tolist())
            assert np.array_equal(np.r_[a.ball, a.velocity], point['trace'][t]['evaluation'])
            end, truncated, _ = panel.C.O.advance(a, action)
            assert not truncated and (not end or t + 1 == len(point['actions']))
        assert point['rgb'] == rgb.hexdigest()
        assert panel.digest_json(point['events']) == panel.digest_json(a.events)
    return dict(rgb=rgb.hexdigest(), packets=packets, fallback=fallback)


def run():
    ROOT.mkdir(exist_ok=True)
    pairs.checked()
    games = []
    with rig.setup(3, 'common134') as (env, fit):
        for role, i in [(role, i) for role in reversed(pairs.ROLES) for i in reversed(pairs.INDICES)]:
            path = pairs.path(role, i)
            game = _read(path)
            assert game['fit'] == _hash(fit) and game['protocol'] == _hash(pairs.PLAN)
            point, = game['points']
            games.append(dict(role=role, index=i, source=_hash(path), **capture(env, fit, point)))
            _write(PUBLIC, dict(code=_hash(Path(__file__)), games=games))
            print(i, rig.cpu(), flush=True)


if __name__ == '__main__':
    run()
