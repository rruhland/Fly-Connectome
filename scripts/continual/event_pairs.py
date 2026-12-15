"""CL179. Reissue table receives. Store public polarity maps, RGB proposals and separate grades."""
from pathlib import Path
import sys
from time import process_time

import numpy as np
from scipy.spatial.transform import Rotation

from . import camera_recall as camera, event_visibility as proxy
from .camera_recall import _read, _write, digest, live, view

ROOT = Path('artifacts/cl179_event_transfer')
TRAIN = (2, 3, 4)
TEST = (0, 1, 5, 6, 7)
SOURCE = Path('artifacts/tt2256_wrist_cross')


def exposure(mj, views, aperture, pose, detector):
    x, y, z, off = pose
    views.aperture = aperture - off * views.axes[:, 2]
    correction = Rotation.from_rotvec(np.deg2rad([x,y,z])).as_matrix()
    rgb = view.capture(mj, views, correction)
    hit = detector(rgb)
    xy = hit.center if hit is not None and hit.area >= 2 else [np.nan, np.nan]
    renderer = views.renderer
    renderer.enable_segmentation_rendering()
    try:
        seg = renderer.render()
    finally:
        renderer.disable_segmentation_rendering()
    mask = (seg[:,:,0] == views.ball.id) & (seg[:,:,1] == mj.mjtObj.mjOBJ_GEOM)
    return proxy.log_luma(rgb, 1.), xy, mask


def run(game, core):
    sys.setrecursionlimit(5000)
    import mujoco as mj
    from scripts.experimental import so101_replay_capture as replay, tt29_fast_camera as detect
    start_cpu = process_time()
    path = SOURCE / f'game-{game}.json.gz'
    p = _read(path)['points'][0]
    contacts = [e for e in p['events'] if e['kind']=='contact']
    start = next(e['step'] for e in contacts if e['side']==-1)
    end = next((e['step'] for e in contacts if e['side']==1), start+45)
    ticks = range(start//2*2, end, 2)
    poses = camera.POSES[:1] if game in TRAIN else (camera.POSES[0], camera.POSES[-1])
    rows = []
    with replay.table_world('wrist', core) as (a, _):
        cfg = _read(live.CAMERA)['camera']
        views = view.c.WristViews(mj, a, cfg, None)
        base = np.array(views.aperture)
        a.launch(p['shot'], card=p['card'])
        a.partner.reset(seed=p['card']['seed'])
        for tick, command in enumerate(p['actions']):
            if tick in ticks:
                np.testing.assert_array_equal(a.ball, p['trace'][tick]['evaluation'][:3])
                images = [exposure(mj, views, base, pose, detect.native_ball_pixels) for pose in poses]
                frame = views.gripper.xmat.reshape(3,3).copy()
                luma, xy, mask = map(np.array, zip(*images))
                if tick != ticks.start:
                    events = proxy.signed_proxy(luma-prev, .12)
                    rot = np.rad2deg(Rotation.from_matrix(prior.T@frame).magnitude())
                    rows.append(dict(events=events, xy=xy, mask=mask, tick=tick, rotation=rot))
                prev, prior = luma, frame
            done, cap, _ = replay.H.C.O.advance(a, command)
            assert not cap and done == (tick+1==len(p['actions']))
        assert replay.digest_json(a.events) == replay.digest_json(p['events'])
        assert replay.digest_json(a.point_placements()) == p['placements']
    assert len(rows) == len(ticks)-1
    data = ROOT/f'pairs-{game}.npz'
    np.savez_compressed(data, **{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files = {path, data, ROOT/'PROTOCOL.md', Path(__file__), live.CAMERA}
    files.update(Path(k.__file__) for k in (replay, detect, view, view.c, proxy, camera))
    _write(data.with_suffix('.json'), dict(launch=p['card']['id'], commands=len(p['actions']),
           cpu=process_time()-start_cpu, poses=poses, mujoco=mj.__version__,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    print(game, len(rows), flush=True)


if __name__ == '__main__':
    for game in TRAIN+TEST:
        run(game, 1)
