"""Render a smaller public-gaze frustum at the original pixel scale."""
from argparse import ArgumentParser
from contextlib import closing
from pathlib import Path
from time import process_time

import mujoco
import numpy as np

from . import tt1086_public_crop as C
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1087_crop_frustum')


def crop_camera(camera, box, width, height):
    left, top, w, h = box
    bottom = camera.frustum_bottom
    scale = (camera.frustum_top-bottom)/height
    camera.frustum_center += ((left+w/2)-width/2)*scale
    camera.frustum_bottom = bottom + (height-top-h)*scale
    camera.frustum_top = bottom + (height-top)*scale


class CropFrustum(C.PublicCrop):
    def partial(self, regions):
        renderer = C._scene(self)
        scene = renderer.scene
        if scene.enabletransform or any(camera.orthographic for camera in scene.camera):
            return None
        width, height = self.arena.width, self.arena.height
        eyes = len(regions)
        w, h = C.SIZE
        cameras = regions if eyes == 2 else regions*2
        for camera, box in zip(scene.camera, cameras, strict=True):
            crop_camera(camera, box, width, height)
        renderer._gl_context.make_current()
        rect = mujoco.MjrRect(0, 0, w*eyes, h)
        con = renderer._mjr_context
        mujoco.mjr_render(rect, scene, con)
        crop = np.empty((h, w*eyes, 3), dtype=np.uint8)
        mujoco.mjr_readPixels(crop, None, rect, con)

        names = ('wrist',) if eyes == 1 else ('left', 'wrist')
        frames, sights = {}, {}
        for i, (name, (left, top, w, h)) in enumerate(zip(names, regions, strict=True)):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[top:top+h, left:left+w] = crop[::-1, i*w:(i+1)*w]
            sight = C.F.V._sight(frame)
            if sight is None:
                return None
            u, v = sight.center
            if min(u-left, left+w-1-u, v-top, top+h-1-v) <= 2*sight.radius+3:
                return None
            frames[name], sights[name] = frame, sight
        return frames, sights


def audit(source, limit):
    path = C.F.T.ROOT/f'{source}.json.gz'
    past = _read(path)
    trial = past['trial']
    times = []
    for world_type in (C.F.V.WristWorld, CropFrustum):
        with closing(world_type(view=trial['view'], physics=trial['physics'])) as world:
            world.reset(trial['seed'])
            world.rgb()
            t0 = process_time()
            unequal, missing, maximum = [], 0, 0.
            count = min(limit, trial['ticks'])
            for i, command in enumerate(trial['actions'][:count]):
                x, q, ref = world.observe()
                x0, q0, ref0 = past['history'][i]
                np.testing.assert_array_equal(q, q0)
                np.testing.assert_array_equal(ref, ref0)
                if (x is None) != (x0 is None):
                    missing += 1
                    unequal.append(i)
                elif x is not None and x.tolist() != x0:
                    unequal.append(i)
                    maximum = max(maximum, float(np.max(np.abs(x-x0))))
                world.step(command)
            times.append(dict(mode=world_type.__name__, ticks=count, process_cpu=process_time()-t0,
                              mismatches=unequal, missing=missing, max_error=maximum,
                              crops=dict(getattr(world, 'counts', ()))))
    return dict(source=source, sha256=_hash(path), trials=times)


def run(sources, limit):
    C.F.detector()
    ROOT.mkdir(exist_ok=True)
    rows = []
    for source in sources:
        rows.append(audit(source, limit))
        _write(ROOT/f'benchmark-{limit}.json', dict(rows=rows, size=C.SIZE, script=_hash(Path(__file__))))
        print(rows[-1], flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=60)
    parser.add_argument('--sources', nargs='+', default=C.F.SOURCES)
    args = parser.parse_args()
    run(args.sources, args.limit)
