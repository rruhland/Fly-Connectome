"""Offline development simulator with the complete CL2087 pitch preparation."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import keep_motion135 as prior, learned_aim146 as actor
from . import soft_stop131_check as audit
from .keep_motion135 import study, fast, delivery, STEPS, replace
from .soft_stop131_train import rig, base

ROOT = Path("artifacts/cl2146_learned_aim")
PLAN = ROOT/"PROTOCOL.md"
CPP = Path(__file__).with_suffix(".cpp")
PROFILES = {"old": fast.OLD, "middle": fast.MIDDLE}


def inputs(files):
    files.update({PLAN, Path(__file__), CPP, Path(actor.__file__), Path(audit.__file__),
                  Path(audit.old.__file__), Path(prior.__file__), Path(study.__file__)})
    models = prior.load(files)[0]
    return {"old": models[1], "middle": models[0]}


def code(pair):
    text = study.body(pair).split('extern "C" int face96_trials(')[0]
    # All motor inputs remain relative to the actual held reference. The upper
    # and lower travel constraints apply in BOTH absolute and local counts.
    changes = [
        ("double* out,double* trace){", "double* out,double* trace,T origin){"),
        ("Drive brain{};", "Drive brain{}; int arrived=-1;"),
        ("T before=brain.shift;", """if(fresh)arrived=j;
            if(arrived<0)throw std::logic_error("unobserved turn");
            T before=brain.shift;"""),
        ("q,dq,j/30.-eye.stamp);", """q,dq,(j-arrived)/30.);
            for(int k=0;k<3;k++)u[k]=limit(u[k],ref[k]+origin[k],rate[k]);"""),
        ("int start=steps,end=steps;", """for(int k=0;k<3;k++)
            q[k]=std::nearbyint(buf[2+k])-origin[k];
        int start=steps,end=steps;"""),
        ("double value=std::nearbyint(buf[21*26+2+k])",
         "double value=std::nearbyint(buf[21*26+2+k])-origin[k]"),
        ("world.court.step(ref.data(),", """T absolute{};
                for(int i=0;i<3;i++)absolute[i]=origin[i]+ref[i];
                world.court.step(absolute.data(),"""),
        ("state.court.step(ref.data(),", """T absolute{};
        for(int i=0;i<3;i++){
            absolute[i]=origin[i]+ref[i];
            if(std::abs(absolute[i])>34. || std::abs(ref[i])>34.)
                throw std::logic_error("bad reference");
        }
        state.court.step(absolute.data(),""")]
    for a,b in changes:
        text = replace(text,a,b)
    return text+CPP.read_text()


@lru_cache(maxsize=2)
def native(pair):
    if pair not in PROFILES.values():
        raise ValueError("invalid profile")
    fn = rig.blade.compile_source(code(pair)).aim146
    v = rig.blade.ARRAY
    fn.argtypes = [v]*8+[ct.c_int,ct.c_int,v,v,v]
    fn.restype = ct.c_int
    return fn


@lru_cache(maxsize=512)
def path(target):
    """Bounded feedback from a hypothetical externally confirmed neutral."""
    a = rig.play.initialization(target)[1:]
    if not (1 <= len(a) <= 40):
        raise ValueError("invalid preparation")
    return np.pad(a,((0,40-len(a)),(0,0))),len(a)


def sample(d,j,w,name,target,memory,mode="carry"):
    g,f = d.p.shape[:2]
    if (not g or j not in range(f) or d.p.shape != (g,f,192) or d.config.shape != (g,30)
            or d.k.shape != (g,3,3,11) or d.lens.shape != (g,f,STEPS,7)
            or memory.shape != (g,10) or np.shape(target) != (g,3) or np.shape(w) != (72,)):
        raise ValueError("invalid comparison")
    pre, sizes = zip(*(path(actor.triple(u,16)) for u in target))
    args = [np.require(a,dtype=float,requirements="AC") for a in
            (base.prior(),w,d.p[:,j],d.k,d.config,d.lens[:,j],pre,sizes)]
    noise = args[5]
    if (not all(np.isfinite(a).all() for a in (*args,memory))
            or (noise[...,0] < 0).any() or (noise[...,0] > 60).any()
            or np.any((noise[...,0] > 0) & (noise[...,1]+.00481 > np.arange(STEPS)/30.))):
        raise ValueError("invalid simulated history")
    out = np.empty((g,24))
    trace = np.empty((g,STEPS,26))
    if native(PROFILES[name])(*args,g,fast.MODES.index(mode),memory,out,trace):
        raise ValueError("outside the joint model")
    if not np.isfinite(out).all() or not np.isfinite(trace).all():
        raise ArithmeticError("invalid simulated offer")
    return out, trace


def read(rows):
    return actor.reading((r[7],r[5],bool(r[0])) for r in rows if r[1])
