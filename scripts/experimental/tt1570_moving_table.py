"""Observe moving table strokes through the corrected wrist and fixed left lens."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt1530_feed_transfer as S
from .tt4_transfer_trial import _read, _hash, _write

J, B, H, D, T, V = S.J, S.B, S.H, S.D, S.T.trial, S.D.V
HOME = tuple(np.add(T.HOME, [0., 0., -.17, .17, 0., 0.]))


class Table(T.Table):
    def _arm_home(self, side):
        return (HOME, ()) if side == 1 else super()._arm_home(side)


@contextmanager
def setup(slot):
    with (J.G.longer_neck(), patch.object(B.board, 'drawing', H.B.drawing),
          B.env(int(slot)) as (venue, hw), B.board.builder(B.SPEC)):
        assert hw == _read(H.pilot.ROOT/'summary.json')['hardware']
        a = Table(width=384, height=288, motor_envelope=True, velocity_guard=True, rate_scale=.8)
        try:
            lens = B.CAMERAS['left'][0]
            for name in ('pos', 'quat', 'fovy'):
                getattr(a.model.camera(lens), name)[:] = getattr(venue[0].model.camera(lens), name)
            a.launch(T.offers()[6])
            rig, info = B.hardware(a)
            assert all(info[k] == hw[k] for k in ('aperture', 'board_axes', 'module_g', 'lens_fovy'))
            assert info['blade_grip_m'] > 0 and info['blade_module_m'] > 0
            wrist = H.Calibrated(H.initial(rig.wrist), J.E.Registration(_read(J.FIT)))
            camera = B.StereoRenderer(a)
            camera.cameras[1].fixedcamid = a.model.camera(B.WRIST_CAMERA).id
            try:
                yield a, camera, rig.fixed['left'], wrist, info
            finally:
                camera.close()
        finally:
            a.close()


from hashlib import sha256
import sys
import time

ROOT = Path('artifacts/tt1570_moving_table')
PLAN = ROOT/'protocol.json'
OMEGA = float(np.pi*np.sqrt(9.81/(2*.12)))
AMPLITUDE = .032
# Actuator configuration only. Keep the TT1510 table ball and contact model.
DRIVE = D.Dynamics(poll_steps=3, tau_ms=8., half_play_counts=1.25, gain=.95,
                   strength=.94, armature=1.07, bearing_deg=307., mean_mps=.34,
                   gust_mps=.16, gust_hz=.74)


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (S, J, B, H, D, T, V, J.G, H.B, T.C.A, J.D.M)]
    files += [Path(__file__), J.FIT, T.C.A.MODEL, H.pilot.ROOT/'summary.json']
    jobs = [dict(index=i, phase=(j+shift)*np.pi/2, role=role)
            for i,shift,role in [(6,0,'fit'), (5,.5,'test'), (9,.5,'test')] for j in range(4)]
    _write(PLAN, dict(jobs=jobs, pins={str(f.resolve().relative_to(Path.cwd())):_hash(f)
                                     for f in files}, home=HOME, omega=OMEGA, amplitude=AMPLITUDE,
        method='Corrected wrist and fixed left. An old static table pilot exposed '
        'strut interference at TT1510 HOME. Move elbow and wrist oppositely '
        'and run a shoulder sinusoid. Measure speed at impact from optical '
        'approach and encoders only. Fit harmonic response at four phases of '
        'one moving table feed. Hold out two other feeds and interleaved '
        'phases. Grade y and z velocity of blade center against the final '
        '480 Hz interval before contact. Compare no lag and TT1069 lag. '
        'Require all contacts and at least 25% smaller mean vector error '
        'than unlagged requests on both held feeds. No bounce examples.'))


def command(j, phase, stride):
    def position(i):
        return AMPLITUDE*min(1.,i/7)*np.sin(OMEGA*i/60+phase)
    u = np.zeros(6)
    u[1] = (position(j+1)-position(j))/stride
    assert abs(u[1]) < .8
    return u


def episode(a, shot, phase, optics=None):
    a.launch(shot)
    axis = a._arm_ids[1][2][:5]
    stride = float(a._joint_increments[axis[1]]*8)
    drive = D.Drive(DRIVE, a.model.opt.timestep, a.data.ctrl[axis],
                    a._joint_low[axis], a._joint_high[axis])
    air, contact = a._aerodynamics, a._contacts
    points, joints = [], []
    request = None

    def sample():
        nonlocal request
        air()
        request = a.data.ctrl[axis]
        a.data.ctrl[axis] = drive.advance(request)

    def restore(incoming):
        a.data.ctrl[axis] = request
        contact(incoming)
        points.append(a.paddle.copy())
        joints.append(a.joints.copy())

    digest = sha256()
    history = []
    with patch.object(a, '_aerodynamics', sample), patch.object(a, '_contacts', restore):
        for j in range(47):
            u = command(j, phase, stride)
            q = a.joints.copy()
            ray, mono = None, None
            if optics and 14 <= j <= 42:
                cam, left, wrist = optics
                frames = cam.capture()
                for f in frames.values():
                    digest.update(f.tobytes())
                x, y = [V._sight(frames[k]) for k in ('left','right')]
                if x is not None:
                    ray = left.ray(V.center(left,x)).tolist()
                if y is not None:
                    mono = V.monocular(wrist.at(q),y).tolist()
            history.append(dict(q=q.tolist(), ray=ray, wrist=mono, command=u.tolist()))
            _, _, done, cap, _ = a.step(u, render=False)
            if done or cap:
                break
    if optics:
        return dict(history=history, rgb=digest.hexdigest(), eye=left.eye.tolist(),
                    stride=stride, events=a.events.copy())
    module = B.board.Clear(a)
    faults = [i for i,q in enumerate(joints) if module.at(q)]
    assert not faults
    check = T.audit(a.events)
    impact = next((v for v in a.events if v['kind']=='contact' and v['side']==1), None)
    if impact:
        i = round(impact['time']*480)-1
        assert np.array_equal(points[i], impact['racket'])
        check.update(velocity=((points[i]-points[i-1])*480).tolist(),
                     onset_tick=i/8)
    return dict(physical=check, samples=len(points), events=a.events.copy())


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    start = time.process_time()
    with setup(slot) as (a,cam,left,wrist,hw):
        DRIVE.install(a)
        for i,job in enumerate(p['jobs']):
            shot = T.offers()[job['index']]
            z = episode(a,shot,job['phase'],(cam,left,wrist))
            check = episode(a,shot,job['phase'])
            assert check.pop('events') == z['events']
            _write(ROOT/f'trial-{i}.json.gz', dict(z, **check, hardware=hw, protocol=_hash(PLAN)))
            print(i,round(time.process_time()-start,1),flush=True)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
