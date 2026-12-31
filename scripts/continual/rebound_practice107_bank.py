"""Only the optical activation and training distribution differ from CL2096."""
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
import ctypes as ct

import numpy as np

from . import face_lesson96_bank as base, rebound_practice107 as motion
from .face_lesson96_bank import W,bank,rig,delivery,MODES,c,play,config,prior

ROOT=Path("artifacts/cl2107_rebound_practice")
PLAN=ROOT/"PROTOCOL.md"


def replace(text,old,new):
    if text.count(old)!=1:
        raise RuntimeError("Training source changed")
    return text.replace(old,new)


def body():
    # Preserve optics, closed-loop response, controls and motion charges.
    src=replace(base.CPP.read_text(),"int last=-100;",
                "int last=-100; double down=-1.e6;")
    src=replace(src,"if(!expired && !locked && v<-.45 && depth<noise[5] && dt<=.070)",
        """if(v<-.52)down=noise[1];
                    if(!expired && !locked && noise[1]>down && noise[1]-down<=.14 &&
                       v>.18 && v*dt>.005 && h>-.005 && h<.095 && depth>.018 && depth<.195)""")
    # Match the order of operations in edge_return_shift.target so an ULP
    # at an integer stopping-distance boundary cannot take a tick away.
    motor=base.CPP.with_suffix(".hpp").read_text()
    motor=replace(motor,"1.2*b*s[2]+1.4*x*s[3]+1.1*std::abs(x)*s[5]",
                 "(1.2*s[2])*b+(1.4*s[3])*x+(1.1*s[5])*std::abs(x)")
    src=replace(src,'#include "face_lesson96.hpp"',motor)
    grade=bank.CPP.read_text().split("struct Grade {",1)[1].split("void run(",1)[0]
    return rig.source()+"""
namespace practice65 {
constexpr int steps=50,outputs=15;
struct Grade {"""+grade+"}\n"+src


@lru_cache(maxsize=1)
def native():
    lib=rig.blade.compile_source(body())
    vec=rig.blade.ARRAY
    fn=lib.face96_trials
    fn.argtypes=[vec,vec,ct.c_int,vec,vec,vec,vec,ct.c_int,ct.c_int,ct.c_int,vec,
                  ct.c_void_p,ct.c_void_p]
    fn.restype=ct.c_int
    return fn


def sources():
    return base.sources()|{Path(__file__),Path(motion.__file__),PLAN}


def create(seed,rooms,offers,difficulty=1.,challenge=False):
    draw=base.create(seed,rooms,offers,difficulty,challenge)
    rng=np.random.default_rng([seed,107])
    shift=rng.uniform(-.035,.215,(rooms,1))+rng.uniform(-.025,.025,(rooms,offers))
    draw.p[:,:,117]+=np.clip(shift,0.,.24)
    return draw


def run(*args,**kwargs):
    with patch.object(base,"native",native):
        return base.run(*args,**kwargs)
