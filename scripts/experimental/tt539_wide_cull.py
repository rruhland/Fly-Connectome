"""Opt-in conservative scene culling for the unchanged fixed-wide packed raster."""
from contextlib import contextmanager
from time import process_time, perf_counter
from unittest.mock import patch

import mujoco

from .tt54_packed_stereo import PackedStereo
from .tt91_packed_retina import cull_kernel


class Controller:
    """Renderer-only geometry. The player still receives only the actual RGB."""
    def __init__(self,camera):
        if not isinstance(camera,PackedStereo) or camera.hardware is None:
            raise ValueError('TT539 requires the original actual PackedStereo backend')
        self.camera=camera
        self.original_prepare=camera._prepare
        self.original_capture=camera.capture
        self.function=cull_kernel()[0]
        scene=camera.renderer.scene
        self.first=scene.geoms[0]
        self.left,self.right=scene.camera
        self.pointers=(self.first.pos.ctypes.data,self.left.pos.ctypes.data,self.right.pos.ctypes.data)
        self.enabled=False
        self.reset()

    def reset(self):
        self.submitted=0;self.removed=0;self.prepares=0
        self.prepare_cpu=0.;self.cull_cpu=0.;self.capture_cpu=0.;self.capture_wall=0.;self.captures=0

    def prepare(self,category):
        before=process_time()
        self.original_prepare(category)
        self.prepare_cpu+=process_time()-before
        self.prepares+=1
        scene=self.camera.renderer.scene
        if self.enabled and int(category)==int(mujoco.mjtCatBit.mjCAT_DYNAMIC) and scene.ngeom:
            self.submitted+=scene.ngeom
            before=process_time()
            removed=self.function(*self.pointers,scene.ngeom,self.first.type,self.first.objid,
                                  self.left.frustum_width,self.camera.arena.model._address)
            if not 0<=removed<=scene.ngeom:raise ValueError('Invalid renderer scene compaction')
            scene.ngeom-=removed
            self.removed+=removed
            self.cull_cpu+=process_time()-before

    def capture(self):
        before,wall=process_time(),perf_counter()
        out=self.original_capture()
        self.capture_cpu+=process_time()-before;self.capture_wall+=perf_counter()-wall;self.captures+=1
        return out

    def statistics(self):
        return dict(enabled=self.enabled,prepares=self.prepares,captures=self.captures,
                    dynamic_geoms_before_cull=self.submitted,removed=self.removed,
                    prepare_cpu_s=self.prepare_cpu,cull_cpu_s=self.cull_cpu,
                    capture_cpu_s=self.capture_cpu,capture_wall_s=self.capture_wall)

    @contextmanager
    def installed(self):
        with patch.object(self.camera,'_prepare',self.prepare),patch.object(self.camera,'capture',self.capture):
            yield self
