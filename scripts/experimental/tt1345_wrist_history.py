"""Rebuild the four TT1170 wrist-only games and separate RGB evidence from grades."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import tt1170_shared_streaks as source, tt1175_camera_controls as rig
from . import tt1120_wrist_audit as capture
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path('artifacts/tt1345_wrist_history')
PLAN = ROOT/'protocol.json'
PUBLIC = ROOT/'observations.json.gz'
GRADES = ROOT/'grades.json.gz'
C = rig.C


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    games = source.completed('wrist')
    assert len(games) == 4 and all(len(g['points']) == 1 for g in games)
    files = [Path(m.__file__) for m in (source, rig, capture, capture.L, C.eye)]
    files += [Path(__file__), rig.PLAN, source.PLAN, source.J.FIT, source.ROOT/'wrist-start.json',
              *[source.path('wrist', i) for i in range(4)]]
    _write(PLAN, dict(pins={str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files},
        method='Reissue all TT1170 wrist-only controls and require exact RGB hashes and '
        'native events. Log only orange silhouettes and encoder-derived lens poses for '
        'algorithm replay, separate estimates and evaluator labels for grading.'))


def games():
    rig.checked()
    assert all(_hash(Path(f)) == h for f, h in _read(PLAN)['pins'].items())
    return source.completed('wrist')


def run():
    if not PLAN.exists():
        design()
    public, grade = [], []
    with rig.setup(0, 'common134') as (env, fit):
        a, nominal = env[0], env[4]
        for game in games():
            pt, = game['points']
            tracker = capture.L.WristOnly(nominal, C.eye.Registration(_read(fit)))
            rgb, packets, rows = sha256(), [], []
            with C.S.C.NEAR.local.partner.enabled([]):
                a.launch(pt['shot'], card=pt['card'])
                a.partner.reset(seed=pt['card']['seed'])
                for t, action in enumerate(pt['actions']):
                    q = a.joints.copy()
                    frame = a.render_wrist() if not t%2 else None
                    if frame is not None:
                        packets.append(capture.packet(tracker.at(q), frame))
                        rgb.update(frame.tobytes())
                    x = tracker.step(t, frame, q)
                    rows.append(dict(evaluation=np.r_[a.ball, a.velocity].tolist(),
                                     estimates=dict(stock=x.tolist() if x is not None else None)))
                    end, cap, _ = C.O.advance(a, action)
                    assert not cap and end == (t+1 == len(pt['actions']))
                assert digest_json(a.events) == digest_json(pt['events']) and rgb.hexdigest() == pt['rgb']
            public.append(dict(rgb=pt['rgb'], packets=packets))
            grade.append(rows)
            print(game['index'], len(rows), C.evaluate(rows), rig.cpu(), flush=True)
    _write(PUBLIC, dict(protocol=_hash(PLAN), games=public))
    _write(GRADES, dict(protocol=_hash(PLAN), public=_hash(PUBLIC), games=grade))


if __name__ == '__main__':
    run()
