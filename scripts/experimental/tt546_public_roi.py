"""Partial real stereo images in the original projection, aimed by previous public fits."""
import ctypes
from collections import Counter
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import process_time,perf_counter

import mujoco
import numpy as np

from .tt54_packed_stereo import PackedStereo
from .tt29_fast_camera import native_ball_pixels
from . import tt536_interleaved_vision as V

WIDTH,HEIGHT=160,128
MAX_AGE=.075
MAX_RMS=2.10
MAX_DEPTH_SIGMA=.141


@lru_cache(maxsize=1)
def kernel():
    work=TemporaryDirectory(prefix='tt546-stencil-roi-');target=Path(work.name)/'roi.so'
    source=Path(__file__).with_name('tt546_roi_pixels.cpp')
    subprocess.run(['c++','-std=c++17','-O3','-shared','-fPIC','-I',str(Path(mujoco.__file__).parent/'include'),
                    str(source),'-l:libGL.so.1','-o',str(target)],
                   check=True,capture_output=True)
    library=ctypes.CDLL(str(target));p=ctypes.c_void_p;i=ctypes.c_int
    library.roi_begin.argtypes=(p,);library.roi_begin.restype=None
    library.roi_end.argtypes=();library.roi_end.restype=i
    library.roi_read.argtypes=(i,i,i,p,p,p,p,p,p);library.roi_read.restype=None
    library.roi_cull.argtypes=(p,p,p,i,i,i,p,i,i,p);library.roi_cull.restype=i
    return library,work


class Camera:
    """Only set_public() supplies the gaze prior. Arena is used by rendering only."""
    def __init__(self,wide,rig):
        if not isinstance(wide,PackedStereo) or wide.hardware is None:
            raise ValueError('Require actual original packed stereo for the ROI sensor')
        self.wide=wide;self.rig=rig;self.native=kernel()[0]
        self.color=np.empty((2,WIDTH*HEIGHT,4),np.uint8)
        self.depth=np.empty((2,WIDTH*HEIGHT,2),np.float32)
        self.prior=None;self.now=0.;self.count=Counter();self.rows=[]
        self.last_frame=None;self.last_regions=None;self.last_cropped=False

    def set_public(self,x,estimate_time,fit):
        self.prior=None
        if x is None or fit is None:return
        if not np.all(np.isfinite(x)):return
        self.prior=dict(x=np.asarray(x).copy(),estimate_time=float(estimate_time),
            image_time=float(fit.time),rms=float(fit.rms),depth_sigma=float(fit.depth_sigma))

    def regions(self):
        p=self.prior
        if p is None:return None,'cold'
        if not 0.<=self.now-p['image_time']<=MAX_AGE:return None,'stale'
        if not(p['rms']<=MAX_RMS and p['depth_sigma']<=MAX_DEPTH_SIGMA):return None,'uncertain'
        x=p['x'];pos=x[:3]+max(0.,self.now-p['estimate_time'])*x[3:]
        regions=[]
        for name in ('left','right'):
            uv=np.asarray(self.rig.fixed[name].project(pos)[:2])
            if not np.all(np.isfinite(uv)) or not(0<=uv[0]<384 and 0<=uv[1]<288):
                return None,'offscreen_prediction'
            left=int(np.clip(np.rint(uv[0])-WIDTH//2,0,384-WIDTH))
            top=int(np.clip(np.rint(uv[1])-HEIGHT//2,0,288-HEIGHT))
            regions.append((left,top,WIDTH,HEIGHT))
        return regions,None

    def crop(self,regions):
        cam=self.wide;renderer=cam.renderer
        cam._prepare(mujoco.mjtCatBit.mjCAT_DYNAMIC);renderer._gl_context.make_current()
        boxes=np.asarray([(left+eye*384,288-top-height,width,height)
            for eye,(left,top,width,height) in enumerate(regions)],dtype=np.int32)
        scene=renderer.scene;first=scene.geoms[0]
        if scene.enabletransform:raise ValueError('Unreviewed transformed ROI scene')
        submitted=scene.ngeom
        removed=self.native.roi_cull(first.pos.ctypes.data,scene.camera[0].pos.ctypes.data,
            scene.camera[1].pos.ctypes.data,submitted,first.type,first.objid,boxes.ctypes.data,384,288,
            cam.arena.model._address) if submitted else 0
        if not 0<=removed<=submitted:raise ValueError('Invalid ROI geometry compaction')
        scene.ngeom-=removed
        self.count['submitted_geoms']+=submitted;self.count['culled_geoms']+=removed
        self.native.roi_begin(boxes.ctypes.data)
        try:
            mujoco.mjr_render(renderer._rect,renderer.scene,renderer._mjr_context)
        finally:
            active=self.native.roi_end()
        if not active:raise ValueError('Native renderer disabled the requested stencil mask')
        frame=np.empty_like(cam.background)
        self.native.roi_read(768,288,WIDTH*HEIGHT,boxes.ctypes.data,self.color.ctypes.data,self.depth.ctypes.data,
                             cam.background.ctypes.data,cam.background_depth.ctypes.data,frame.ctypes.data)
        return cam._split(frame[::-1])

    @staticmethod
    def supported(frames,regions):
        for name,(left,top,width,height) in zip(('left','right'),regions,strict=True):
            sight=native_ball_pixels(frames[name])
            if sight is None or sight.clipped:return False
            u,v=sight.center;pad=2*sight.radius+3
            if min(u-left,left+width-1-u,v-top,top+height-1-v)<=pad:return False
        return True

    def capture(self):
        cpu,wall=process_time(),perf_counter();regions,reason=self.regions();cropped=False
        if regions is not None:
            frames=self.crop(regions);self.count['roi_exposures']+=1
            if self.supported(frames,regions):cropped=True;self.count['roi_used']+=1
            else:reason='no_supported_blob';frames=self.wide.capture();self.count['reacquired_full']+=1
        else:frames=self.wide.capture();self.count['direct_full']+=1
        self.count['scheduled_stereo']+=1
        if reason is not None:self.count[reason]+=1
        self.rows.append(dict(time=self.now,cropped=cropped,regions=regions,reason=reason,
            prior=None if self.prior is None else {k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in self.prior.items()},
            cpu_s=process_time()-cpu,wall_s=perf_counter()-wall))
        self.last_frame=frames;self.last_regions=regions if cropped else None;self.last_cropped=cropped
        return frames


class Observer(V.Interleaved):
    """Same two trained 30 Hz estimators. Only their actual image FOV changes."""
    def __init__(self,rig,dt,wide):
        super().__init__(rig,dt,True)
        self.camera=Camera(wide,rig)

    def step(self,t,cam,q):
        self.camera.now=t*self.dt
        result=super().step(t,self.camera,q)
        _,x,used,_,_=result
        track=self.odd if used else self.base
        self.camera.set_public(x,t*self.dt,track.eye.latest)
        return result
