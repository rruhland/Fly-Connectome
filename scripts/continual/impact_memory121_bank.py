"""Native population training from CL2107 plus the learned recurrent features."""
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
import ctypes as ct

import numpy as np

from . import rebound_practice107_screen as source,impact_memory121 as motor
from .rebound_practice107_bank import c,delivery,bank,rig,config,replace
from .impact_memory121 import W,MODES

ROOT=Path("artifacts/cl2121_impact_memory")
PLAN=ROOT/"PROTOCOL.md"
CPP=Path(__file__).with_name("impact_memory121.hpp")
base=source.fast.base


@lru_cache(maxsize=1)
def prior():
    v=np.r_[source.fast.prior(),source.load()[0]]
    assert v.shape==(154,) and np.isfinite(v).all()
    return v


def sources():
    return source.train.sources()|{Path(motor.__file__),Path(__file__),Path(source.__file__),
           PLAN,CPP,source.train.FIT,source.train.CHECK}


def body():
    src=source.fast.body()
    for old,new in [
        ("namespace lab96 {",CPP.read_text()+"\nnamespace lab96 {"),
        ("Drive brain{};","Drive brain{}; learned121::Traces signals{};"),
        ("brain.delta(w,learn,mode,","brain.delta(prior+106,learn,mode,"),
        ("u=brain.issue(", "signals.add(w,brain,learn,mode,change,eye.h,eye.v,eye.stamp,"
              "fresh,ref,rate,dq);\n            u=brain.issue("),
        ("if(mode!=1 && mode!=2)saved=learn;", """
    double support=std::clamp((out[8]-.014)/.031,0.,1.)*std::clamp((out[7]+.05)/.20,0.,1.);
    for(int j=3;j<=std::min(7,score.ordinal);j++){
        double a=std::clamp((score.clearance[j]-.006)/.047,0.,1.);
        double b=std::clamp((score.speed[j]+.03)/.24,0.,1.);
        out[0]+=support*(.25*a+.45*b+1.9*a*b);
        support*=.25+.75*std::min(1.,1.6*a*b);
    }
    out[0]+=.45*(out[1]>=2)+2.2*(out[1]>=3)+1.1*(out[1]>=4)-.000075*rough;
    if(mode!=1 && mode!=2)saved=learn;""")]:
        src=replace(src,old,new)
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


def create(seed,rooms,offers,difficulty=1.,challenge=False):
    if challenge:
        return source.fast.create(seed,rooms,offers,difficulty,True)
    draw=base.create(seed,rooms,offers,difficulty)
    rng=np.random.default_rng([seed,121])
    high=rng.uniform(0.,1.,(rooms,1))<.72
    shift=rng.uniform(0.,.19,(rooms,1))
    shift=np.where(high,rng.uniform(.10,.225,(rooms,1)),shift)
    draw.p[:,:,117]+=np.clip(shift+rng.uniform(-.024,.024,(rooms,offers)),0.,.24)
    # 2 is the rotating desk attachment, 3 mild and 4 strong.
    z=draw.config
    z[(z[:,2]==1.)&(rng.uniform(size=rooms)<.75),2]=3.
    z[(z[:,2]==-1.)&(rng.uniform(size=rooms)<.55),2]=4.
    return draw


def run(*args,**kwargs):
    with patch.multiple(base,native=native,prior=prior):
        return base.run(*args,**kwargs)
