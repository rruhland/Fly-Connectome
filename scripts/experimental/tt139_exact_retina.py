"""Same RGB views with exact optional wide and packed readback reuse."""

import ctypes
import os
from pathlib import Path
import subprocess
import sys
from functools import lru_cache
from tempfile import TemporaryDirectory
from time import process_time

import mujoco
import numpy as np

from .tt91_packed_retina import CulledMonoCrop,CulledMonoRetina


@lru_cache(maxsize=1)
def library():
    work=TemporaryDirectory(prefix="tt139-readback-")
    file=Path(work.name)/"readback.so"
    subprocess.run(["c++","-std=c++17","-O3","-fPIC","-shared",str(Path(__file__).with_name("tt139_readback.cpp")),
                    "-l:libGL.so.1","-o",str(file)],check=True,capture_output=True)
    so=ctypes.CDLL(str(file))
    i,p,u=ctypes.c_int,ctypes.c_void_p,ctypes.c_uint
    signature={"start_pair":((i,i),u),"enqueue_eye":((u,i,i,i),None),
               "pixels_pair":((u,i,i,p),ctypes.c_bool),"pixels_bgra":((i,i,p),None),"close_pair":((u,),None),
               "create_stage":((i,i,p),ctypes.c_bool),"stage_eye":((u,u,i,i,i),None),
               "get_stage":((u,i,i,p),None),"close_stage":((p,),None)}
    for name,(args,res) in signature.items():
        f=getattr(so,name);f.argtypes=args;f.restype=res
    return so,work


class ReadbackCrop(CulledMonoCrop):
    technique="pbo"

    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.hardware=None
        self.pbo=None
        self.stage=None
        self.draw_cpu=0.
        self.fetch_cpu=0.
        self.fallback=None
        try:
            self.enable()
        except (ImportError,RuntimeError,subprocess.SubprocessError,OSError) as e:
            self.fallback=str(e)

    def enable(self):
        r=self.renderer
        if (os.environ.get("MUJOCO_GL", "").lower()!="egl" or os.environ.get("PYOPENGL_PLATFORM")!="egl"
                or sys.byteorder!="little" or self.size!=192 or self.arena.detail!="preview" or r._gl_context is None):
            raise RuntimeError("Unreviewed standard crop context")
        r._gl_context.make_current()
        from OpenGL import GL as gl
        from OpenGL.error import GLError
        driver=gl.glGetString(gl.GL_RENDERER)
        c=r._mjr_context
        if (not driver or not driver.startswith(b"llvmpipe") or c.currentBuffer!=mujoco.mjtFramebuffer.mjFB_OFFSCREEN
                or (self.technique!="stage" and c.offSamples!=0)):
            raise RuntimeError("Unreviewed llvmpipe RGBA preview framebuffer")
        try:
            expected={gl.GL_PACK_ROW_LENGTH:0,gl.GL_PACK_SKIP_ROWS:0,gl.GL_PACK_SKIP_PIXELS:0,
                      gl.GL_PIXEL_PACK_BUFFER_BINDING:0}
            if any(int(gl.glGetIntegerv(k))!=v for k,v in expected.items()):
                raise RuntimeError("Unexpected GL pixel packing")
            binding=gl.glGetFramebufferAttachmentParameteriv(gl.GL_FRAMEBUFFER,gl.GL_COLOR_ATTACHMENT0,gl.GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE)
            if int(binding)!=gl.GL_RENDERBUFFER:
                raise RuntimeError("Unexpected stock RGB render attachment")
            slot=gl.glGetFramebufferAttachmentParameteriv(gl.GL_FRAMEBUFFER,gl.GL_COLOR_ATTACHMENT0,gl.GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME)
            gl.glBindRenderbuffer(gl.GL_RENDERBUFFER,slot)
            try:
                format=gl.glGetRenderbufferParameteriv(gl.GL_RENDERBUFFER,gl.GL_RENDERBUFFER_INTERNAL_FORMAT)
            finally:
                gl.glBindRenderbuffer(gl.GL_RENDERBUFFER,0)
            if int(format)!=gl.GL_RGBA8 or r._rect.left!=0 or r._rect.bottom!=0:
                raise RuntimeError("Unreviewed output storage or viewport")
        except GLError as e:
            raise RuntimeError("Native pixel packing unsupported") from e
        self.hardware=library()[0]
        if self.technique=="pbo":
            self.pbo=self.hardware.start_pair(self.size,self.size)
            if not self.pbo:
                self.hardware=None
                raise RuntimeError("No native buffer available")
        if self.technique=="stage":
            names=(ctypes.c_uint*2)()
            if not self.hardware.create_stage(self.size,self.size,names):
                self.hardware.close_stage(names)
                self.hardware=None
                raise RuntimeError("No complete native resolve target")
            self.stage=names

    def capture_at(self,centers):
        if self.hardware is None:
            return super().capture_at(centers)
        r=self.renderer;size=self.size
        tick=process_time()
        scene=self.aim(centers)
        vector=("pos","forward","up")
        scalar=("frustum_bottom","frustum_center","frustum_far","frustum_near","frustum_top","frustum_width","orthographic")
        cameras=[([getattr(c,k).copy() for k in vector],[getattr(c,k) for k in scalar]) for c in scene.camera]
        scene.stereo=mujoco.mjtStereo.mjSTEREO_NONE
        r._gl_context.make_current()
        out=np.empty((size,size*2,4) if self.stage else (2,size,size,4),dtype=np.uint8)
        self.prepare_cpu+=process_time()-tick
        begin=process_time()
        for i,(v,s) in enumerate(cameras):
            for c in scene.camera:
                for k,a in zip(vector,v,strict=True):getattr(c,k)[:]=a
                for k,a in zip(scalar,s,strict=True):setattr(c,k,a)
            take=process_time();mujoco.mjr_render(r._rect,scene,r._mjr_context);self.draw_cpu+=process_time()-take
            take=process_time()
            if self.stage:
                self.hardware.stage_eye(r._mjr_context.offFBO,self.stage[0],size,size,i)
            elif self.pbo:
                self.hardware.enqueue_eye(self.pbo,size,size,i)
            else:
                self.hardware.pixels_bgra(size,size,out[i].ctypes.data)
            self.fetch_cpu+=process_time()-take
        if self.pbo:
            take=process_time(); ok=self.hardware.pixels_pair(self.pbo,size,size,out.ctypes.data)
            self.fetch_cpu+=process_time()-take
            if not ok:raise RuntimeError("Packed eye readback could not be mapped")
        if self.stage:
            take=process_time();self.hardware.get_stage(self.stage[0],size,size,out.ctypes.data)
            self.fetch_cpu+=process_time()-take
        self.render_cpu+=process_time()-begin
        if self.stage:
            return {"left":out[::-1,:size,2::-1],"right":out[::-1,size:,2::-1]}
        return {name:out[i,::-1,:,2::-1] for i,name in enumerate(("left","right"))}

    def close(self):
        if self.stage:
            self.renderer._gl_context.make_current()
            self.hardware.close_stage(self.stage)
            self.stage=None
        if self.pbo:
            self.renderer._gl_context.make_current()
            self.hardware.close_pair(self.pbo)
            self.pbo=None
        super().close()


class DirectCrop(ReadbackCrop):
    technique="direct"


class PboRetina(CulledMonoRetina):
    crop_factory=ReadbackCrop


class BgraRetina(CulledMonoRetina):
    crop_factory=DirectCrop


class StagedCrop(ReadbackCrop):
    technique="stage"


class StagedRetina(CulledMonoRetina):
    crop_factory=StagedCrop


class SameExposureWide:
    """Coalesce one ordinary fixed camera on an exact repeated timestamp.

    One physical point per cache lifetime. Repeated calls must see the same
    fixed scene at the same integration instant, with no external visual
    mutation between them. Both callers must treat the returned RGB as
    read-only. Observers get only a real previously rendered RGB exposure.
    The cache key never uses live ball or geometry state.
    """
    def __init__(self,camera,public_time):
        self.camera,self.public_time=camera,public_time
        self.reset()

    def reset(self):
        self.previous=None; self.frame=None; self.renders=0;self.hits=0;self.cpu=0.

    def capture(self):
        now=self.public_time()
        if self.frame is not None and self.previous==now:
            self.hits+=1
            return self.frame
        t=process_time();frame=self.camera.capture()
        self.cpu+=process_time()-t
        self.renders+=1;self.previous=now;self.frame=frame
        return frame

    def __getattr__(self,name):
        return getattr(self.camera,name)
