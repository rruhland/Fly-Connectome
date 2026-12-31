"""Acquisition only. Share CL2107 training fields and optical approximation."""
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
import ctypes as ct
import json
import numpy as np

from . import rebound_practice107_screen as source, predictive_hand116 as motor
from .rebound_practice107_bank import c,delivery,bank,rig,create,config,replace
from .predictive_hand116 import MODES,W

ROOT=Path("artifacts/cl2116_predictive_hand")
PLAN=ROOT/"PROTOCOL.md"
PRIOR=Path("artifacts/cl2112_motor_phase/prior.json")
CPP=Path(__file__).with_suffix(".hpp").with_name("predictive_hand116.hpp")
base=source.fast.base


@lru_cache(maxsize=1)
def prior():
    table=json.loads(PRIOR.read_bytes())["models"]["rotary"]
    old=source.load()[0]
    a=np.r_[source.fast.prior(),old,np.asarray(table).ravel()]
    if a.shape!=(199,) or not np.isfinite(a).all():
        raise ValueError("expected 106, 48 and 45 coefficients")
    return a


def sources():
    return source.train.sources()|{PLAN,CPP,PRIOR,Path(__file__),Path(motor.__file__),
         Path(motor.movement.__file__),Path(source.__file__),source.train.FIT,source.train.CHECK}


def body():
    src=source.fast.body()
    changes=[
        ("namespace lab96 {",CPP.read_text()+"\nnamespace lab96 {"),
        ("Lesson& saved","lab116::Book& saved"),
        ("Lesson learn=mode==1 || mode==2?Lesson{}:saved;",
            "Lesson learn{};lab116::Tick tracker{};if(mode==1)saved=lab116::Book{}; "
            "if(!saved.n)saved.init(prior+154,mode);"),
        ("brain.delta(w,learn,mode,","brain.delta(prior+106,learn,2,"),
        ("u=brain.issue(", "tracker.add(saved,prior+154,w,mode,eye.h,eye.v,ref,rate,q,dq,change);"
             "\n            u=brain.issue("),
        ("if(mode!=1 && mode!=2)saved=learn;", """
    double both=std::min(out[10],out[12]);
    out[0]+=.85*std::clamp((both-.005)/.05,0.,1.)+.45*(out[1]>=2)+.48*(out[1]>=3)
             -.00014*rough;"""),
        ("std::vector<Lesson> saved","std::vector<lab116::Book> saved"),
        ("std::copy(z.weights.begin(),z.weights.end(),end+dest*(taps+1));",
         "for(int i=0;i<3;i++)for(int m=0;m<3;m++)end[dest*(taps+1)+3*i+m]=z.weights[i][m];"),
        ("+taps]=z.updates;","+taps]=z.n;")]
    for a,b in changes:
        src=replace(src,a,b)
    return src


@lru_cache(maxsize=1)
def native():
    lib=rig.blade.compile_source(body())
    vec=rig.blade.ARRAY
    fn=lib.face96_trials
    fn.argtypes=[vec,vec,ct.c_int,vec,vec,vec,vec,ct.c_int,ct.c_int,ct.c_int,vec,
                  ct.c_void_p,ct.c_void_p]
    fn.restype=ct.c_int
    return fn


def run(*args,**kwargs):
    with patch.multiple(base,native=native,prior=prior,MODES=MODES):
        return base.run(*args,**kwargs)
