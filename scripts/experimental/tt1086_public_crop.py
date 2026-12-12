"""Benchmark a public-gaze crop with the original viewport and occluders."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
import ctypes
from functools import cache
from pathlib import Path
from time import process_time

import mujoco
import numpy as np

from . import tt1085_exact_camera as F
from .tt1060_bounce_world import DT
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1086_public_crop')
SIZE = (128, 112)


@cache
def _read_rgb():
    read = ctypes.CDLL('libGL.so.1').glReadPixels
    read.argtypes = (*(ctypes.c_int,)*4, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p)
    read.restype = None
    return read


def _scene(world):
    arena = world.arena
    if world.view == 'hybrid':
        if world._renderer is None:
            world._renderer = F.StereoRenderer(arena)
            world._renderer.cameras[1].fixedcamid = arena.model.camera(F.V.WRIST_CAMERA).id
        world._renderer._prepare(mujoco.mjtCatBit.mjCAT_ALL)
        return world._renderer.renderer
    arena._color_roles()
    mujoco.mj_kinematics(arena.model, arena.data)
    mujoco.mj_camlight(arena.model, arena.data)
    renderer = arena._view_renderer()
    renderer.update_scene(arena.data, camera=F.V.WRIST_CAMERA)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
    return renderer


def _region(camera, guess):
    u, v, depth = camera.project(guess)
    if not np.isfinite([u, v, depth]).all() or depth <= 0:
        return None
    if not(0 <= u < camera.width and 0 <= v < camera.height):
        return None
    width, height = SIZE
    left = int(np.clip(int(u)-width//2, 0, camera.width-width))
    top = int(np.clip(int(v)-height//2, 0, camera.height-height))
    return left, top, width, height


class PublicCrop(F.V.WristWorld):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.counts = Counter()
        self.times = Counter()
        self.stencil = F.frustum_kernel()[0]
        self.crop_sights = None

    def regions(self):
        if self._last is None or self._seen != self.ticks-1:
            return None
        guess = self._last if self._x is None else self._last + self._x[3:]*DT
        wrist = self._wrist.at(self.arena.joints)
        cameras = [wrist] if self.view == 'wrist' else [self._lenses['left'], wrist]
        boxes = [_region(camera, guess) for camera in cameras]
        return None if any(box is None for box in boxes) else boxes

    def partial(self, regions):
        renderer = _scene(self)
        con = renderer._mjr_context
        if con.offSamples or renderer.scene.enabletransform:
            return None
        width, height = self.arena.width, self.arena.height
        boxes = [(left+i*width, height-top-h, w, h) for i, (left, top, w, h) in enumerate(regions)]
        # The existing stencil kernel initializes two boxes. Duplicate the only
        # region for monocular play so its viewport and scene stay unchanged.
        stencil_boxes = np.asarray(boxes if len(boxes) == 2 else boxes*2, dtype=np.int32)
        renderer._gl_context.make_current()
        self.stencil.roi_begin(stencil_boxes.ctypes.data)
        try:
            mujoco.mjr_render(renderer._rect, renderer.scene, con)
        finally:
            active = self.stencil.roi_end()
        if not active:
            return None

        names = ('wrist',) if self.view == 'wrist' else ('left', 'wrist')
        frames, sights = {}, {}
        for name, (left, top, w, h), (x, y, _, _) in zip(names, regions, boxes, strict=True):
            rgb = np.empty((h, w, 3), np.uint8)
            _read_rgb()(x, y, w, h, 0x1907, 0x1401, rgb.ctypes.data)
            frame = np.zeros((height, width, 3), np.uint8)
            frame[top:top+h, left:left+w] = rgb[::-1]
            sight = F.V._sight(frame)
            if sight is None:
                return None
            cx, cy = sight.center
            if min(cx-left, left+w-1-cx, cy-top, top+h-1-cy) <= 2*sight.radius + 3:
                return None
            frames[name] = frame
            sights[name] = sight
        return frames, sights

    def rgb(self):
        begin = process_time()
        self.crop_sights = None
        regions = self.regions()
        if regions is not None:
            self.counts['attempts'] += 1
            crop = self.partial(regions)
            if crop is not None:
                frames, self.crop_sights = crop
                self.counts['used'] += 1
                self.times['crop_cpu'] += process_time()-begin
                return frames
            self.counts['reacquired'] += 1
        self.counts['full'] += 1
        frames = super().rgb()
        self.times['full_cpu'] += process_time()-begin
        return frames

    def _position(self, frames, q):
        if self.crop_sights is None:
            return super()._position(frames, q)
        wrist = self._wrist.at(q)
        sight = self.crop_sights['wrist']
        if self.view == 'wrist':
            return F.V.monocular(wrist, sight)
        return F.V.hybrid(self._lenses['left'], wrist, self.crop_sights['left'], sight)


def audit(source, count):
    path = F.T.ROOT/f'{source}.json.gz'
    previous = _read(path)
    trial = previous['trial']
    count = min(count, trial['ticks'])
    options = dict(view=trial['view'], physics=trial['physics'])
    rows = []
    for camera in (F.V.WristWorld, PublicCrop):
        with closing(camera(**options)) as world:
            world.reset(trial['seed'])
            world.rgb()
            start = process_time()
            mismatches = []
            for t, u in enumerate(trial['actions'][:count]):
                x, q, ref = world.observe()
                observation = [None if x is None else x.tolist(), q.tolist(), ref.tolist()]
                if observation != previous['history'][t]:
                    mismatches.append(t)
                world.step(u)
            elapsed = process_time()-start
            if camera is F.V.WristWorld and mismatches:
                raise ValueError('TT1070 original camera did not reproduce its public history')
            rows.append(dict(mode=camera.__name__, ticks=count, mismatches=mismatches, cpu=elapsed,
                             crop_counts=dict(getattr(world, 'counts', ())),
                             phase_cpu=dict(getattr(world, 'times', ()))))
    return dict(source=str(path), source_sha256=_hash(path), rows=rows)


def run(sources, count):
    F.detector()
    F.frustum_kernel()
    result = []
    ROOT.mkdir(exist_ok=True)
    for source in sources:
        result.append(audit(source, count))
        _write(ROOT/f'benchmark-{count}.json', dict(results=result, size=SIZE, script=_hash(Path(__file__))))
        print(result[-1], flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=60)
    parser.add_argument('--sources', nargs='+', default=F.SOURCES)
    args = parser.parse_args()
    run(args.sources, args.limit)
