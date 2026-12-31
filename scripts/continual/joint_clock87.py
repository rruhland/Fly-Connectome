"""CL2087. Offline 30 Hz receipts, dense pitch integration and shared mount motion."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import wrist_clock79 as body, blade_clock84 as blade
from . import blade_clock84_replay as earlier, ready_stance73_play as play
from .ready_stance73_play import c,stance

ROOT=Path("artifacts/cl2087_joint_clock")
PLAN=ROOT/"PROTOCOL.md"
CPP=Path(__file__).with_suffix(".cpp")
BODIES=Path("artifacts/cl2079_wrist_clock/bodies.json")
NAMES=earlier.NATIVE


def sources():
    return {Path(__file__),CPP,CPP.with_suffix(".hpp"),PLAN,BODIES,Path(earlier.__file__),
            Path(blade.__file__),blade.CPP.with_suffix(".hpp"),Path(body.__file__),
            Path(body.__file__).with_suffix(".hpp"),Path(body.__file__).with_suffix(".cpp"),
            *play.sources()}


def source():
    # Retain the exact original contact, gravity and output arithmetic in a
    # temporary build. Validate in tests against the earlier dense mirror.
    once=earlier.once
    src=c.CPP.read_text().split('extern "C" int lane_bytes()')[0]
    def block(src,left,right,new):
        if src.count(left)!=1 or src.count(right)!=1:
            raise ValueError("field implementation changed")
        return src[:src.index(left)]+new+src[src.index(right):]
    src=once(src,'double* samples, bool dense)', 'double* samples, bool dense, motion87::Motor& motor, bool preparing)')
    src=block(src,'        std::memcpy(ref[j%10]','        // At most one accepted',"""
        motor.begin(u);
        double prior_phase=0.;
""")
    src=block(src,'            for(int i:{0,4})reading','            auto frame=pose',"""
            const auto measured=motor.position(prior_phase/30.,f/30.);
            prior_phase=f;
            for(int a=0;a<3;a++)reading[a+1]=s.ready[a+1]+measured[a]*rad*tick;
""")
    src=once(src,'for(auto& mode:modes)','if(motor.kind<0)for(auto& mode:modes)')
    src=once(src,'            V next=base+n*flex;',"""
            V next=base+n*flex;
            if(motor.kind>=0){
                auto shift=motor.blade.advance(blade84::models[motor.kind],speed,dt);
                double length=std::hypot(n[0],n[2]);
                V along{-n[1]*n[0]/length,length,-n[1]*n[2]/length};
                flex=shift.normal;
                next=base+n*flex+along*shift.along;
                n=n*std::cos(shift.angle)-along*std::sin(shift.angle);
            }
            if(!preparing){
""")
    src=once(src,'            face=next; n0=n;', '            }\n            face=next; n0=n;')
    src=once(src,'        q=end;','        q=reading;')
    return '#include "joint_clock87.hpp"\n'+src+'\n'+CPP.read_text()


@lru_cache(maxsize=1)
def library():
    lib=blade.compile_source(source())
    lib.size87.argtypes=[]
    lib.size87.restype=ct.c_int
    mem=np.ctypeslib.ndpointer(dtype=np.uint8,flags=("C_CONTIGUOUS","ALIGNED","WRITEABLE"))
    vec=blade.ARRAY
    lib.init87.argtypes=[mem,vec,vec,ct.c_void_p,ct.c_double,ct.c_int,vec,ct.c_int,vec]
    lib.step87.argtypes=[mem,vec,ct.c_int,vec]
    return lib


def vector(v):
    return np.require(v,dtype=float,requirements="AC")


class Court:
    """Same relative pitch interface. The arm is not reset after the prelude."""
    def __init__(self,params,kernels,reference,*,law=None,delay=None,tool="legacy",hold=36):
        p=vector(np.atleast_2d(params))
        if p.shape!=(1,192) or not np.isfinite(p).all():
            raise ValueError("one finite lane expected")
        if (np.any(p[:,106:108]) or np.any(p[:,110:115]) or np.any(p[:,124:128])
                or np.any(p[:,[131,132,136,137]]) or hold not in range(0,151)):
            raise ValueError("an initial stationary lane and valid hold are required")
        c.Court(p)
        k=vector(kernels)
        if k.shape!=(3,3,11) or not np.isfinite(k).all() or np.any(k[:,:,-1]!=k[0,:,-1]):
            raise ValueError("invalid signed response")
        if law is None:
            if delay is not None:
                raise ValueError("signed model already contains acknowledgement timing")
            model=None
            delay=.0075
        else:
            model=body._law(law)
            delay=.007602 if delay is None else delay
        self.kind=NAMES.index(tool)
        self.size=1
        self.neutral=np.asarray(reference,dtype=float).reshape(3)
        start=play.initialization(self.neutral)
        self.prefix=vector(np.vstack([start[1:],np.tile(self.neutral,(hold,1))]))
        self.lib=library()
        self.mem=np.empty(self.lib.size87(),dtype=np.uint8)
        if self.mem.ctypes.data%8:
            raise ValueError("unaligned lane")
        pre=np.empty((22*len(self.prefix)+1,26))
        if self.lib.init87(self.mem,p,k,None if model is None else model.ctypes.data,delay,self.kind-1,
                           self.prefix,len(self.prefix),pre):
            raise ValueError("preparation outside response model")
        self.pre=pre[:-1].reshape(-1,22,26)
        self.start=pre[-1:].copy()
        self.offset=self.start[:,2:5].copy()
        self.start[:,2:5]=0.
        self.failed=False

    def advance(self,u,*,dense=False):
        a=np.asarray(u,float)
        if (a.ndim!=3 or len(a)!=1 or a.shape[2]!=5 or not a.shape[1] or not np.isfinite(a).all()
              or np.any(a[:,:,[0,4]]) or (abs(a[:,:,1:4]+self.neutral)>34.).any()):
            raise ValueError("invalid pitch references")
        targets=vector(a[0,:,1:4]+self.neutral)
        out=np.empty((1,len(targets),22,26))
        if self.failed or self.lib.step87(self.mem,targets,len(targets),out) or not np.isfinite(out).all():
            self.failed=True
            raise ValueError("outside response model")
        out[:,:,:,2:5]-=self.offset[:,None,None]
        if dense:
            return out
        final=out[:,:,-1].copy()
        final[:,:,c.LIFT:c.APPARENT+1]=out[:,:,:,c.LIFT:c.APPARENT+1].sum(axis=2)
        return final

    def step(self,commands,*,dense=False):
        return self.advance(np.asarray(commands)[:,None],dense=dense)[:,0]


class Attached:
    """For a moving shared mount pass its full pose without extra lens flex."""
    def __init__(self,camera):
        self.camera=camera

    def step(self,samples):
        coupled=np.array(samples,copy=True)
        coupled[...,c.FLEX]=0.
        return self.camera.step(coupled)

    def __getattr__(self,key):
        return getattr(self.camera,key)
