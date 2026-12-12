"""Pilot exact RGB readback and frustum rejection on TT1070 scenes."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
import ctypes
from functools import cache
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from unittest.mock import patch

import mujoco
import numpy as np

from . import tt1061_wrist_bounce as V, tt1070_wrist_switch as T
from .tt29_fast_camera import StereoRenderer, detector
from .tt546_public_roi import kernel as frustum_kernel
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1085_exact_camera')
CPP = Path(__file__).with_suffix('.cpp')
SOURCES = ('native-hybrid-0', 'native-wrist-2')


@cache
def readback_kernel():
    folder = TemporaryDirectory(prefix='tt1085-packed-rgb-')
    library = Path(folder.name)/'readback.so'
    subprocess.run(['c++', '-std=c++17', '-O3', '-shared', '-fPIC', str(CPP),
                    '-l:libGL.so.1', '-o', str(library)], check=True)
    read = ctypes.CDLL(str(library)).packed_rgb
    read.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint,
                     ctypes.c_void_p, ctypes.c_void_p)
    read.restype = None
    return read, folder


class RGB:
    """Use the original MuJoCo raster and pack the final RGB readback."""

    def __init__(self, renderer, eyes):
        from OpenGL import GL

        self.renderer = renderer
        self.eyes = eyes
        self.height = renderer.height
        self.width = renderer.width//eyes
        self.packed = np.empty((self.height, renderer.width, 4), np.uint8)
        context = renderer._mjr_context
        renderer._gl_context.make_current()
        driver = GL.glGetString(GL.GL_RENDERER)
        if (sys.byteorder != 'little' or renderer.width % eyes or
                not driver or not driver.startswith(b'llvmpipe') or
                context.currentBuffer != mujoco.mjtFramebuffer.mjFB_OFFSCREEN or
                context.readPixelFormat != GL.GL_RGB or not context.offFBO or
                (context.offSamples and not context.offFBO_r)):
            raise ValueError('Unsupported packed RGB framebuffer')
        self.driver = driver.decode()
        self.samples = context.offSamples
        self.read = readback_kernel()[0]

    def capture(self):
        renderer = self.renderer
        con = renderer._mjr_context
        renderer._gl_context.make_current()
        mujoco.mjr_render(renderer._rect, renderer.scene, con)
        output = np.empty((self.eyes, self.height, self.width, 3), dtype=np.uint8)
        self.read(self.width, self.height, self.eyes, con.offFBO,
                  con.offFBO_r if self.samples else 0, self.packed.ctypes.data, output.ctypes.data)
        return output


def reject_offscreen(renderer, arena, eyes):
    scene = renderer.scene
    if (scene.enabletransform or scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] or
            scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] or not scene.ngeom):
        return 0
    width, height = renderer.width//eyes, renderer.height
    boxes = np.asarray([(0, 0, width, height), (width, 0, width, height)], dtype=np.int32)
    first = scene.geoms[0]
    front = scene.camera[0] if eyes == 1 else scene.camera[1]
    removed = frustum_kernel()[0].roi_cull(
        first.pos.ctypes.data, scene.camera[0].pos.ctypes.data, front.pos.ctypes.data, scene.ngeom,
        first.type, first.objid, boxes.ctypes.data, width, height, arena.model._address)
    scene.ngeom -= removed
    return removed


class ExactWorld(V.WristWorld):
    """Preserve the public observation contract and the actual rasterized scenes."""

    def __init__(self, *, cull=False, **kwargs):
        super().__init__(**kwargs)
        self.cull = cull
        self.packed = None
        self.rejected = 0

    def rgb(self):
        arena = self.arena
        if self.view == 'hybrid':
            if self._renderer is None:
                self._renderer = StereoRenderer(arena)
                self._renderer.cameras[1].fixedcamid = arena.model.camera(V.WRIST_CAMERA).id
            self._renderer._prepare(mujoco.mjtCatBit.mjCAT_ALL)
            renderer, eyes = self._renderer.renderer, 2
        else:
            arena._color_roles()
            mujoco.mj_kinematics(arena.model, arena.data)
            mujoco.mj_camlight(arena.model, arena.data)
            renderer, eyes = arena._view_renderer(), 1
            renderer.update_scene(arena.data, camera=V.WRIST_CAMERA)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        if self.packed is None:
            self.packed = RGB(renderer, eyes)
        if self.cull:
            self.rejected += reject_offscreen(renderer, arena, eyes)
        frames = self.packed.capture()
        return {'wrist': frames[0]} if eyes == 1 else {'left': frames[0], 'wrist': frames[1]}


def replay(path, mode, limit):
    previous = _read(path)
    trial = previous['trial']
    count = min(trial['ticks'], limit)
    kwargs = dict(view=trial['view'], physics=trial['physics'])
    world = V.WristWorld(**kwargs) if mode == 'stock' else ExactWorld(cull=mode == 'cull', **kwargs)
    cpu, walls, calls = Counter(), Counter(), Counter()

    def timed(fn, name):
        def run(*args, **kwargs):
            started, wall = process_time(), perf_counter()
            result = fn(*args, **kwargs)
            cpu[name] += process_time()-started
            walls[name] += perf_counter()-wall
            calls[name] += 1
            return result
        return run

    with closing(world):
        world.reset(trial['seed'])
        world.rgb()  # Warm rendering, including lazy context and shader creation.
        for f in ('rgb', '_position', 'observe', 'step'):
            setattr(world, f, timed(getattr(world, f), f))
        old_render, old_read = mujoco.mjr_render, mujoco.mjr_readPixels
        wall = perf_counter()
        with (patch.object(mujoco, 'mjr_render', timed(old_render, 'render')),
              patch.object(mujoco, 'mjr_readPixels', timed(old_read, 'stock_readback'))):
            for t, u in enumerate(trial['actions'][:count]):
                x, q, ref = world.observe()
                public = [None if x is None else x.tolist(), q.tolist(), ref.tolist()]
                if public != previous['history'][t]:
                    raise ValueError(f'{path.name} {mode} public row {t} changed')
                world.step(u)
        wall = perf_counter()-wall
        result = world.record()
        full = count == trial['ticks']
        if full and result != trial:
            mismatch = [k for k in trial if trial[k] != result[k]]
            raise ValueError(f'{path.name} {mode} archived fields changed: {mismatch}')
        renderer = world._renderer.renderer if trial['view'] == 'hybrid' else world.arena._view_renderer()
        return dict(mode=mode, ticks=count, exact_archive=full, rgb=result['rgb_sha256'], cpu=dict(cpu),
                    wall_s=wall, wall=dict(walls), calls=dict(calls), samples=renderer._mjr_context.offSamples,
                    rejected=getattr(world, 'rejected', None))


def run(limit, modes, sources):
    readback_kernel()
    detector()
    if 'cull' in modes:
        frustum_kernel()
    results, pins = {}, {}
    ROOT.mkdir(exist_ok=True)
    for source in sources:
        path = T.ROOT/f'{source}.json.gz'
        rows = results[source] = [replay(path, mode, limit) for mode in modes]
        if len({row['rgb'] for row in rows}) != 1:
            raise ValueError(f'{source} accelerated readback differs from stock RGB')
        pins[str(path)] = _hash(path)
        _write(ROOT/f'benchmark-{limit}.json', dict(results=results, pins=pins, script=_hash(Path(__file__)),
                                                    native=_hash(CPP), mujoco=mujoco.__version__))
        print(source, rows, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=40)
    parser.add_argument('--modes', nargs='+', choices=('stock', 'packed', 'cull'),
                        default=('stock', 'packed', 'cull'))
    parser.add_argument('--sources', nargs='+', default=SOURCES)
    args = parser.parse_args()
    run(args.limit, args.modes, args.sources)
