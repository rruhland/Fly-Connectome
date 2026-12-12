"""Matched TT1175 position and rate comparison on the same moving assembly."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt1175_camera_controls as task, tt1176_camera_review as review
from . import tt1265_oblique as sensor, tt1150_shared_player as switch
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

ROOT = Path('artifacts/tt1266_oblique_pilot')
PLAN = ROOT/'protocol.json'
C = task.C
BASE = 'common134'
NEW = 'oblique'
ROLES = (BASE, 'ellipse', NEW)


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    files = [Path(__file__), Path(sensor.__file__), Path(review.__file__), task.PLAN,
             *[task.path(BASE, i) for i in range(task.T.N)]]
    files.extend([Path(switch.__file__), Path(switch.api.__file__), switch.PLAN])
    for view in ('wrist', 'hybrid'):
        files.append(switch.U.ROOT/f'{view}-geared-0.json.gz')
    _write(PLAN, dict(pins={str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files},
        cap=task.CAP, n=task.T.N, method='Historical TT1175 134 degree camera panel. '
        'Inspecting indices 0 and 4 identified clipping near the first bounce. '
        'Replay original commands to first contact, require all estimates from the '
        'original tracker match its tape. Compare perspective correction plus '
        'ellipse acceptance and 8 mm ray gate with and without the TT37 left ray '
        'bridge. Then play all eight in order with the bridge, identical frozen '
        'orientation, TT937 motor and score rule. No post-cap experience. '
        'Verify both geared drop replays with TT1150.'))


def replay(env, fit, deck, i):
    a, renderer, _, rig, nominal, _ = env
    game = _read(task.path(BASE, i))
    pt = review.audit(game, deck, task.CAP)[1]
    targets = review.inputs(pt)
    trackers = {}
    for name in ROLES:
        constructor = C.eye.WristVision if name == BASE else sensor.ObliqueVision
        extra = {} if name == BASE else dict(fallback=name == NEW)
        trackers[name] = constructor(rig.fixed['left'], nominal, C.OPTIC,
                    memory=C.eye.Registration(_read(fit)), learn=False, **extra)
    rows = []
    with C.S.C.NEAR.local.partner.enabled([]):
        a.launch(pt['shot'], card=pt['card'])
        a.partner.reset(seed=pt['card']['seed'])
        for t, u in enumerate(pt['actions'][:max(targets)+1]):
            q = a.joints.copy()
            frames = C.capture(renderer) if not t%2 else None
            estimates = {}
            for k, v in trackers.items():
                x = v.step(t, frames, q)
                estimates[k] = None if x is None else x.tolist()
            assert estimates[BASE] == pt['trace'][t]['estimates'][BASE]
            if t in targets:
                truth = np.r_[a.ball, a.velocity].tolist()
                assert truth == targets[t]['evaluation']
                rows.append(dict(t=t, evaluation=truth, estimates=estimates))
            end, cap, _ = C.O.advance(a, u)
            assert not end and not cap
    return rows


def run(core, limit=155):
    deck = task.checked()
    assert not (ROOT/'matched.json.gz').exists()
    with task.setup(core, BASE) as (env, fit):
        groups = [replay(env, fit, deck, i) for i in range(task.T.N)]
        _write(ROOT/'matched.json.gz', dict(protocol=_hash(PLAN), groups=groups))
        print('matched', task.cpu(), C.evaluate(sum(groups, [])), flush=True)
        player = task.L.player.OnlinePlayer()
        memory = C.eye.Registration(_read(fit))
        with patch.object(C.eye, 'WristVision', sensor.ObliqueVision):
            for i in range(task.T.N):
                before = digest_json(player.checkpoint())
                count, rows = 0, []
                while True:
                    with C.S.C.NEAR.local.partner.enabled([]):
                        row = task.point(env, deck, NEW, player, memory, i, len(rows), count, limit)
                    rows.append(row)
                    count += row['score']
                    if row['reason'] in ('cap','arm_fault'):
                        break
                assert memory.checkpoint() == _read(fit)
                _write(ROOT/f'{NEW}-{i:02}.json.gz', dict(protocol=_hash(PLAN), role=NEW, index=i,
                    hardware=task.hardware(env[0]), fit=_hash(fit), before=before,
                    end=player.checkpoint(), returns=count, points=rows))
                print(i, count, row['reason'], task.cpu(), flush=True)
        drops = {}
        with task.B.board.builder(task.B.SPEC):
            for view in ('wrist', 'hybrid'):
                w = switch.D.make_world('geared', view=view)
                try:
                    switch.U.configure(w, env)
                    pupil = sensor.CameraPlayer(env[4], w.limits, switch.W.CENTER, switch.W.RISE,
                        left=env[3].fixed['left'] if view == 'hybrid' else None)
                    pupil.table.restore(player.checkpoint())
                    pupil.begin('table')
                    result = switch.bounce(pupil, w, _read(switch.U.ROOT/f'{view}-geared-0.json.gz'))
                    assert pupil.table.checkpoint() == player.checkpoint()
                    drops[view] = result
                    print(view, result, task.cpu(), flush=True)
                finally:
                    w.close()
        _write(ROOT/'drops.json', dict(protocol=_hash(PLAN), drops=drops))


if __name__ == '__main__':
    import sys
    if sys.argv[1] == 'design':
        design()
    else:
        run(4)
