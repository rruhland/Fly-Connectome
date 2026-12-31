"""Fast population sessions, using the original CL2014 kinematics and CL2019 responses."""
from dataclasses import dataclass
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from . import desk_lessons60_bank as prior, response_rate39_bank as dynamics
from . import field_rates_train as es, field_court as field

ROOT=Path("artifacts/cl2065_return_cycle")
PLAN=ROOT/"PROTOCOL.md"
CPP=Path(__file__).with_name("return_cycle65.cpp")
W=72
STEPS=50
OUT=15
MODES=("carry","reset","frozen","erase")


def sources():
    m=prior.delivery.sim
    return {PLAN,CPP,CPP.with_suffix(".hpp"),Path(__file__),Path(es.__file__),m.replay.SOURCE,
            Path(dynamics.__file__),Path(field.__file__),field.CPP,field.CPP.with_name("fast_impact.cpp"),
            field.CPP.with_name("sliding_impact.inc"),Path(prior.sample.fitted.__file__),
            Path(prior.sample.fitted.drops.__file__),prior.sample.fitted.drops.OLD,
            prior.sample.fitted.drops.CURVES,prior.delivery.fit.FIT,Path(prior.__file__)}


@lru_cache(maxsize=1)
def native():
    with tempfile.TemporaryDirectory() as d:
        lib=Path(d)/"session.so"
        subprocess.run(["c++",*field.FLAGS,str(CPP),"-o",str(lib)],check=True)
        fn=ct.CDLL(str(lib)).cycle65_trials
    vec=np.ctypeslib.ndpointer(dtype=np.float64,flags=("C_CONTIGUOUS","ALIGNED"))
    fn.argtypes=[vec,ct.c_int,vec,vec,vec,ct.c_int,ct.c_int,ct.c_int,vec,ct.c_void_p,ct.c_void_p]
    fn.restype=None
    return fn


@dataclass(frozen=True)
class Draw:
    params: np.ndarray
    kernels: np.ndarray
    evidence: np.ndarray


def generate(seed,groups,offers,difficulty=1.,challenge=False):
    """Matched tools and earlier sensory lessons. No arm movement before the gate."""
    if not 0.<=difficulty<=1.:
        raise ValueError("outside course")
    rng=np.random.default_rng(seed)
    rand=rng.uniform
    a=difficulty
    n=groups*offers
    design=np.zeros((groups,9))
    design[:,0]=rand(36.-12*a,45.+17*a,groups)
    design[:,1]=1.
    design[:,2]=rand(-1.,1.,groups)*(.5+4.6*a)
    design[:,3]=rand(-1.,1.,groups)*(2.+16.*a)
    design[:,4]=rng.integers(0,4,groups)
    design[:,5]=rand(.11,.24,groups)
    design[:,6]=rand(.795-.235*a,.83-.035*a,groups)
    design[:,7:9]=rand([.12,0.],[.42,.035],(groups,2))
    design[rng.random(groups)<(.68-.20*a),7:9]=0.
    config=np.repeat(design,offers,axis=0)
    config[:,3]+=rand(-3.,3.,n)*a
    xy=rand(-1.,1.,(n,2))*([.005,.006]+a*np.array([.014,.020]))
    z=rand(.199-.025*a,.234+.060*a,n)
    position=np.column_stack([xy,z])
    velocity=np.column_stack([rand(-1.,1.,(n,2))*(.021+a*np.array([.039,.09])),np.zeros(n)])
    params=prior.sample.fitted.parameters(config,position,velocity)
    kernels=np.stack([dynamics.profile(seed*11+i,"test" if challenge else "train") for i in range(groups)])
    base=prior.kernels()[0]
    kernels=base+(.44+.56*a)*(kernels-base)
    t=np.arange(STEPS)[None]/30.
    phase=rand(.005,.037,(n,1))
    delta=rng.normal(0.,.0026,(n,STEPS))
    received=np.maximum(0.,t-phase+delta)
    slots=np.minimum(60,np.maximum(9,np.rint((t-received+config[:,0:1]/1000.)*600)))
    slots[rng.random((n,STEPS))<(.025+.046*a)]=0.
    slots[:,0]=0.
    scale=rand(.96,1.04,(n,1))*.49/565
    cue=rand(.155-.040*a,.185+.03*a,(n,1))
    noise=rng.normal(0.,.6+.55*a,(n,STEPS,2))
    evidence=np.stack([slots,received,*noise.transpose(2,0,1),
                       np.broadcast_to(scale,slots.shape),np.broadcast_to(cue,slots.shape)],axis=-1)
    return Draw(params.reshape(groups,offers,192),kernels,evidence.reshape(groups,offers,STEPS,6))


def run(draw,weights,mode="carry",trace=False):
    weights=np.atleast_2d(weights)
    g,f=draw.params.shape[:2]
    args=[np.require(x,dtype=float,requirements=["A","C"])
          for x in (weights,draw.params,draw.kernels,draw.evidence)]
    if not (weights.shape==(len(weights),W) and len(weights) and g and f and
            draw.params.shape==(g,f,192) and draw.kernels.shape==(g,3,3,11) and
            draw.evidence.shape==(g,f,STEPS,6) and all(np.isfinite(x).all() for x in args)):
        raise ValueError("dimensions or values")
    if ((draw.params[...,106:108]!=0.).any() or (draw.params[...,110:115]!=0.).any()
        or (draw.kernels[:,:,:,-1]!=draw.kernels[:,:1,:,-1]).any()):
        raise ValueError("require unexcited arm with common asymptote")
    sizes=(len(weights),g,f)
    output=np.empty((*sizes,OUT))
    tape=np.empty((*sizes,STEPS,23)) if trace else None
    saved=np.empty((*sizes,22)) if trace else None
    native()(args[0],len(weights),*args[1:],g,f,MODES.index(mode),output,
             tape.ctypes.data if trace else None,saved.ctypes.data if trace else None)
    if not np.isfinite(output).all():
        raise ArithmeticError("unstable trajectory")
    return (output,tape,saved) if trace else output
