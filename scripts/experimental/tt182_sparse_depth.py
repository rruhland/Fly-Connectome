"""Whole-field RGB chroma feature, with exact native depth only on its support.

This is a detector-only adapter: never expose its sparse RGB arrays as a photo
or to users of intensity, camera registration, or a different chroma detector.
Both ordinary-eye scorers reconstruct exactly the same connected mask.
"""

import ctypes
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
from time import process_time

import mujoco
import numpy as np

from .tt54_packed_stereo import PackedStereo


def orange(rgb):
    r,g,b=np.moveaxis(np.asarray(rgb,dtype=np.int16),-1,0)
    c=r-b; g=100*(g-b)
    return (c>=64) & (g>25*c) & (g<62*c) & (100*b<24*r)


@lru_cache(maxsize=1)
def kernel():
    storage=TemporaryDirectory(prefix='tt182-sparse-depth-')
    so=Path(storage.name)/'depth.so'; src=Path(__file__).with_suffix('.cpp')
    subprocess.run(['c++','-O3','-std=c++17','-shared','-fPIC',str(src),'-l:libGL.so.1','-o',str(so)],check=True,capture_output=True)
    f=ctypes.CDLL(str(so)).depth_support
    f.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*7
    f.restype=ctypes.c_int
    return f, storage


class DetectorStereo(PackedStereo):
    def __init__(self,arena):
        super().__init__(arena)
        self.sample=None;self.guard_reason=self.fallback;self.mask=None
        self.draw_cpu=0.;self.read_cpu=0.;self.full=0;self.sparse=0;self.true_fallbacks=0;self.region_pixels=0
        self.area=np.zeros(2,dtype=np.int32)
        if self.hardware is not None:
            try:
                self.sample=kernel()[0]
                self.mask=orange(self.background).astype(np.uint8)
            except (OSError,subprocess.SubprocessError) as e:
                self.guard_reason=str(e)

    def capture(self):
        if self.sample is None or not self.compatible_context():
            self.true_fallbacks+=1
            return super().capture()
        r=self.renderer
        t=process_time()
        self._prepare(mujoco.mjtCatBit.mjCAT_DYNAMIC)
        r._gl_context.make_current()
        mujoco.mjr_render(r._rect,r.scene,r._mjr_context)
        self.draw_cpu+=process_time()-t
        t=process_time(); frame=np.empty_like(self.background)
        actual=self.sample(768,288,self.color.ctypes.data,self.depth.ctypes.data,
            self.background.ctypes.data,self.background_depth.ctypes.data,self.mask.ctypes.data,
            frame.ctypes.data,self.area.ctypes.data)
        self.read_cpu+=process_time()-t
        self.full+=actual;self.sparse+=1-actual
        self.region_pixels+=768*288 if actual else int(self.area.sum())
        return self._split(frame[::-1])
