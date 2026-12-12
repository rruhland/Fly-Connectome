"""Four-return controls on the historical TT1054 deck, swapping one factor at a time."""
from argparse import ArgumentParser
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from resource import getrusage, RUSAGE_CHILDREN
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt1054_wrist_streaks as T, tt1110_common_body as J
from . import tt1124_wrist_transfer as bounded
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

L, C, H, B = T.live, T.C, J.H, J.B
ROOT = Path('artifacts/tt1175_camera_controls')
PLAN = ROOT/'protocol.json'
CAP = 4
ROLES = ('neck57', 'common134', 'fixed', 'old57')


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    files = [Path(m.__file__) for m in (T, T.match, C, C.eye, C.board, C.replay.W.A.roi,
             L, L.player, J, J.G, H, H.B, B, bounded)]
    files += [Path(__file__), T.PLAN, C.START, C.OPTIC, J.FIT, L.player.DEFAULT,
              C.board.MODEL, H.pilot.ROOT/'summary.json', T.ROOT/'paired.json']
    _write(PLAN, dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        roles=ROLES, cap=CAP, indices=list(range(T.N)), cpu_budget=220,
        method='Historical TT1054 assignments. First four paid legal returns or real arm '
        'fault, including TT462 continuations. Same TT937 initial motor, learning '
        'carried independently in order, no post-cap learning. Freeze both optical '
        'fits. TT1051 hybrid with TT1064 corrected neck, TT1057 shared assembly with '
        'TT1110 hybrid, exact same assembly with TT546 stationary stereo, then TT1051 '
        'hybrid with original neck. Keep the earlier full TT1054 online result as a '
        'separate historical reference only. One core. Report all completed '
        'assignments per role if the process budget prevents finishing the last '
        'control, pair comparisons only on the common prefix. No further trials.'))


def cpu():
    children = getrusage(RUSAGE_CHILDREN)
    return process_time() + children.ru_utime + children.ru_stime


class Limit(Exception):
    pass


def path(role, i):
    return ROOT/f'{role}-{i:02}.json.gz'


def hardware(a):
    b = C.board.Clear(a)
    assert not b.at(a.joints.copy())
    blade = a.model.geom(B.BLADE)
    camera = a.model.body(C.board.CAMERA_BODY)
    foot = a.model.body('learner_wrist_camera_mount')
    return dict(blade=blade.pos.tolist(), aperture=camera.pos.tolist(),
                fovy=float(a.model.camera(C.WRIST_CAMERA).fovy[0]),
                axes=C.board.matrix(camera.quat).tolist(),
                module_g=float(1000*(foot.mass[0]+camera.mass[0])),
                gap_m=min(b.dist(blade.id,j) for j in b.others))


@contextmanager
def setup(core, name):
    if name == 'common134':
        with (J.G.longer_neck(), patch.object(B.board, 'drawing', H.B.drawing),
              B.env(core) as (venue, actual)):
            assert actual == _read(H.pilot.ROOT/'summary.json')['hardware']
            a, pair, wide, rig, _, limits = venue
            yield (a, pair, wide, rig, H.initial(rig.wrist), limits), J.FIT
    elif name == 'neck57':
        with J.G.longer_neck(), C.world(core) as env:
            yield env, C.START
    else:
        assert name == 'old57'
        with C.world(core) as env:
            yield env, C.START


def point(env, deck, role, player, memory, i, j, previous, limit):
    a, pair, wide, rig, nominal, (stride, low, high) = env
    card, shot = T.match.serve(deck, i, j)
    player.begin_point()
    a.launch(shot, card=card)
    a.partner.reset(seed=card['seed'])
    if role == 'fixed':
        sensor = C.replay.W.A.roi.observer(rig, a.control_dt, False, wide)
    else:
        sensor = C.eye.WristVision(rig.fixed['left'], nominal, C.OPTIC, memory=memory, learn=False)
    rgb = sha256()
    ref = np.array(_read(C.S.C.NEAR.source.PLAN)['ready'])
    counter = T.match.PointCounter(previous)
    tape, trace = [], []
    for t in range(a.max_steps):
        if not t%8 and cpu() > limit:
            raise Limit
        q = a.joints.copy()
        if role == 'fixed':
            x = sensor.step(t, wide, q)[1]
        else:
            frames = C.capture(pair) if not t%2 else None
            if frames is not None:
                for v in frames.values():
                    rgb.update(v.tobytes())
            x = sensor.step(t, frames, q)
        u = player.step(x, q, ref)
        tape.append(u.tolist())
        # Only the evaluator stores native state, after the command has been issued.
        trace.append(dict(evaluation=np.r_[a.ball,a.velocity].tolist(),
                          estimates={role:None if x is None else x.tolist()}))
        end, cap, info = C.O.advance(a, u)
        assert not cap
        ref = np.clip(ref+stride*u, low, high)
        counter.observe(info['events'])
        for e in info['events']:
            if e['kind'] == 'legal_return':
                player.on_return(int(e['side']))
        if end or counter.count == CAP:
            break
    else:
        raise RuntimeError('Unresolved point')
    reason = 'cap' if counter.count == CAP else counter.finish()['reason']
    if reason == 'arm_fault':
        player.on_arm_failure()
    assert not player.waiting
    return dict(card=card, shot=shot, point_index=j, reason=reason, score=len(counter.times),
                counted_times=counter.times, actions=tape, trace=trace, events=list(a.events),
                placements=digest_json(a.point_placements()),
                rgb=(sensor.K if role=='fixed' else rgb).hexdigest())


def checked():
    p = _read(PLAN)
    assert all(_hash(Path(k)) == h for k,h in p['pins'].items())
    assert p['roles'] == list(ROLES) and p['cap'] == CAP
    return _read(T.PLAN)['deck']


def run(core, limit):
    deck = checked()
    assert not any(path(role,0).exists() for role in ROLES)
    player = L.player.OnlinePlayer()
    for name, modes in (('neck57',('neck57',)), ('common134',('common134','fixed')), ('old57',('old57',))):
        if cpu() >= limit-2:
            raise Limit
        with setup(core, name) as (env, fit):
            spec = hardware(env[0])
            print(name, spec, cpu(), flush=True)
            for role in modes:
                player.restore(L.player.DEFAULT)
                memory = C.eye.Registration(_read(fit))
                for i in range(T.N):
                    start = cpu()
                    before = digest_json(player.checkpoint())
                    count, rows = 0, []
                    while True:
                        with C.S.C.NEAR.local.partner.enabled([]):
                            row = point(env, deck, role, player, memory, i, len(rows), count, limit)
                        rows.append(row)
                        count += row['score']
                        if row['reason'] in ('cap','arm_fault'):
                            break
                    assert memory.checkpoint() == _read(fit)
                    _write(path(role,i), dict(protocol=_hash(PLAN), role=role, index=i,
                        hardware=spec, fit=None if role=='fixed' else _hash(fit),
                        before=before, end=player.checkpoint(), returns=count, points=rows))
                    print(role, i, count, row['reason'], round(cpu()-start,2), round(cpu(),2), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--core', type=int, default=3)
    opts = parser.parse_args()
    if not PLAN.exists():
        design()
    try:
        run(opts.core, 211.)
    except Limit:
        print('Budget boundary', cpu(), flush=True)
