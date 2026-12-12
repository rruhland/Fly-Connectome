"""Acquire table strike observations with only the wrist camera."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

if __name__ == '__main__':
    sys.setrecursionlimit(5000)

import numpy as np

from . import tt1710_departure_view as departure
from . import tt1960_wrist_registration as target
from . import tt1265_oblique as oblique
from .tt4_transfer_trial import _hash, _read, _write
from .tt29_vision import EncoderCamera, Lens, Sighting

M = departure.M
ROOT = Path('artifacts/tt1990_wrist_feed')
TABLE_DEPTH = -1.014
FIRST_FRAME = 14
MAX_TICKS = 66


@contextmanager
def table():
    """Build the physical court without loading previous camera or paddle fits."""
    with (M.J.G.longer_neck(), patch.object(M.B.board, 'drawing', M.H.B.drawing),
          M.B.board.builder(M.B.SPEC), patch.object(M, 'HOME', departure.HOME)):
        arena = M.Table(width=384, height=288, motor_envelope=True, velocity_guard=True, rate_scale=.8)
        try:
            arena.model.camera(M.B.WRIST_CAMERA).fovy[0] = M.B.FOV
            M.DRIVE.install(arena)
            lens = Lens(arena.width, arena.height, M.B.FOV)
            nominal = M.H.initial(EncoderCamera.from_model(arena.model, lens))
            yield arena, nominal
        finally:
            arena.close()


def detection(camera, rgb):
    sight = M.V.native_ball_pixels(rgb)
    usable = oblique.silhouette(camera, sight)
    if usable is None or usable.area < 9:
        return None
    return [*usable.center.tolist(), usable.radius, usable.clipped, usable.area]


def point(camera, pixels):
    if pixels is None:
        return None
    sight = Sighting(np.asarray(pixels[:2]), *pixels[2:])
    return M.V.monocular(camera, sight)


def plausible(p):
    if p is None:
        return False
    x, y, z = p
    return abs(x) < .23 and -1.24 < y < .17 and .77 < z < 1.70


def acquire(arena, camera, shot, tape=None):
    arena.launch(shot)
    axes = arena._arm_ids[1][2][:5]
    stride = float(arena._joint_increments[axes[1]] * 8)
    drive = M.D.Drive(M.DRIVE, arena.model.opt.timestep, arena.data.ctrl[axes],
                      arena._joint_low[axes], arena._joint_high[axes])
    air, contact = arena._aerodynamics, arena._contacts
    request, joints = None, []

    def advance():
        nonlocal request
        air()
        request = arena.data.ctrl[axes]
        arena.data.ctrl[axes] = drive.advance(request)

    def restore(incoming):
        arena.data.ctrl[axes] = request
        contact(incoming)
        if tape is not None:
            joints.append(arena.joints.copy())

    player, frames, history = departure.View(), sha256(), []
    with patch.object(arena, '_aerodynamics', advance), patch.object(arena, '_contacts', restore):
        for tick in range(MAX_TICKS):
            q = arena.joints.copy()
            if tape is None:
                pixels = None
                if tick >= FIRST_FRAME:
                    arena._color_roles()
                    frame = arena.render_wrist()
                    frames.update(frame)
                    pixels = detection(camera.at(q), frame)
                p = point(camera.at(q), pixels)
                u = player.step(tick, p if plausible(p) else None, stride)
                history.append(dict(q=q.tolist(), pixels=pixels, u=u.tolist()))
            else:
                assert q.tolist() == tape[tick]['q']
                u = tape[tick]['u']
            _, _, done, capped, _ = arena.step(u, render=False)
            if done or capped:
                break

    if tape is not None:
        assert len(tape) == tick + 1
        clear = M.B.board.Clear(arena)
        assert not any(clear.at(q) for q in joints)
        return arena.events.copy(), len(joints)
    return dict(history=history, rgb_sha256=frames.hexdigest(), stride=stride,
                cue=player.cue, reopen=player.reopen), arena.events.copy()


def run():
    ROOT.mkdir(exist_ok=True)
    rotation = target.calibrate()['checkpoint']
    rows = []
    with table() as (arena, nominal):
        _write(ROOT / 'survey.json', target.baseline.survey(nominal))
        camera = M.H.Calibrated(nominal, M.J.E.Registration(rotation))
        for shot in M.T.offers()[2:]:
            z, events = acquire(arena, camera, shot)
            replay, samples = acquire(arena, camera, shot, z['history'])
            assert replay == events
            path = ROOT / f"feed-{shot['id']}.json.gz"
            _write(path, dict(public=z, referee=dict(events=events, samples=samples, shot=shot)))
            rows.append(dict(file=path.name, sha256=_hash(path)))
            visible = [j for j, h in enumerate(z['history']) if h['pixels']]
            print(shot['id'], z['cue'], z['reopen'], visible, M.T.audit(events), flush=True)
    _write(ROOT / 'manifest.json', dict(packets=rows, source=_hash(Path(__file__)),
              survey=_hash(ROOT / 'survey.json'), calibration=_hash(target.ROOT / 'calibration.json')))


if __name__ == '__main__':
    run()
