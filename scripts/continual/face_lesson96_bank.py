"""Accelerated population training with persistent filter weights per arm."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import ctypes as ct

import numpy as np

from . import measured_posture90_bank as acquisition
from .measured_posture90_bank import rig,delivery,app,play,c

ROOT=Path("artifacts/cl2096_face_lesson")
PLAN=ROOT/"PROTOCOL.md"
CPP=Path(__file__).with_name("face_lesson96.cpp")
bank=play.practice.bank
W=48
MODES=("carry","reset","frozen","reverse")
TOOLS=("legacy","rigid","desk_shift","desk_pitch","mild")
N=bank.STEPS


@lru_cache(maxsize=1)
def native():
    grade=bank.CPP.read_text().split("struct Grade {",1)[1].split("void run(",1)[0]
    src=rig.source()+"""
namespace practice65 {
constexpr int steps=50,outputs=15;
struct Grade {"""+grade+"}\n"+CPP.read_text()
    lib=rig.blade.compile_source(src)
    vec=rig.blade.ARRAY
    fn=lib.face96_trials
    fn.argtypes=[vec,vec,ct.c_int,vec,vec,vec,vec,ct.c_int,ct.c_int,ct.c_int,vec,
                  ct.c_void_p,ct.c_void_p]
    fn.restype=ct.c_int
    return fn


@lru_cache(maxsize=1)
def prior():
    m=play.live.prior.player("curve")
    np.testing.assert_array_equal(m.estimate().values(),[.65,0.,0.,0.])
    w=np.r_[m.weights(),app.weights()[1],play.live.coefficients("side")[0]]
    assert w.shape==(106,) and np.isfinite(w).all()
    return w


def sources():
    return acquisition.sources()|bank.sources()|{Path(__file__),CPP,CPP.with_suffix(".hpp"),
              PLAN,Path(play.live.prior.__file__),Path(play.live.active.__file__),
              Path(play.live.active.motor.__file__),Path(play.live.active.law.__file__)}


@dataclass(frozen=True)
class Draw:
    p: np.ndarray
    k: np.ndarray
    config: np.ndarray
    lens: np.ndarray


def create(seed,rooms,offers,difficulty=1.,challenge=False):
    rng=np.random.default_rng([seed,96])
    draw=bank.generate(seed,rooms,offers,difficulty,challenge)
    p=draw.params
    k=draw.kernels
    mechanics=np.zeros((rooms,30))
    # Half the rooms have measured, coupled response. Half of each body
    # group has the stiffer desk modes or an additional severe attachment.
    offset=seed%8
    for i,row in enumerate(mechanics):
        setting=(i+offset)%8
        row[1]=.0075
        if setting%2:
            index=41+rng.integers(5)+(5 if challenge else 0)
            key="coupled" if challenge and setting in (1,5) else f"omit_{index}"
            row[0]=1.
            row[1]=rng.uniform(.007,.019 if challenge else .013)
            row[3:]=rig.body._law(acquisition.ARMS[key])
        row[2]=int([-1,-1,0,0,2,2,1,1][setting])
        if challenge and setting in (6,7):
            row[2]=3
        p[i,:,116]+=rng.uniform(-.007,.007)
        p[i,:,119]+=rng.uniform(-.035,.035)
        p[i,:,117]+=rng.uniform(-.02,.03)
    lens=np.empty((rooms,offers,N,7))
    lens[...,:6]=draw.evidence
    lens[...,6]=rng.normal(0.,.5+.38*difficulty,lens.shape[:-1])
    lens[...,0][lens[...,1]+.00481>np.arange(N)/30.]=0.
    return Draw(p,k,mechanics,lens)


def config(d,i):
    a=d.config[i]
    law=a[3:] if a[0] else None
    return dict(law=law,delay=a[1] if a[0] else None,tool=rig.NAMES[int(a[2])+1])


def run(d,w,mode="carry",trace=False):
    w=np.atleast_2d(w)
    g,f=d.p.shape[:2]
    args=[np.require(v,dtype=float,requirements="AC") for v in (w,d.p,d.k,d.config,d.lens)]
    if (not g or not f or not len(w) or w.shape!=(len(w),W) or d.p.shape!=(g,f,192)
        or d.k.shape!=(g,3,3,11) or d.config.shape!=(g,30) or d.lens.shape!=(g,f,N,7)
        or not all(np.isfinite(x).all() for x in args)
        or np.any(d.lens[...,0]<0.) or np.any(d.lens[...,0]>60.)
        or np.any((d.lens[...,0]>0)&(d.lens[...,1]+.00481>np.arange(N)/30.))):
        raise ValueError("invalid trial")
    shape=(len(w),g,f)
    out=np.empty((*shape,15))
    tape=np.empty((*shape,N,26)) if trace else None
    mem=np.empty((*shape,10)) if trace else None
    if native()(prior(),args[0],len(w),*args[1:],g,f,MODES.index(mode),out,
                tape.ctypes.data if trace else None,mem.ctypes.data if trace else None):
        raise ValueError("outside motion or tool model")
    if not np.isfinite(out).all():
        raise ArithmeticError("invalid movement")
    return (out,tape,mem) if trace else out
