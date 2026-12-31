"""CL2075. Whole-flight rank training. The court is absent from the direct readout."""
from functools import lru_cache
from pathlib import Path
from time import process_time
import ctypes as ct
import subprocess
import sys
import tempfile

import numpy as np

from . import return_cycle65_fit as old
from .return_cycle65_fit import bank, es

ROOT=Path("artifacts/cl2075_sustain")
PLAN=ROOT/"PROTOCOL.md"
CPP=Path(__file__).with_name("sustain75.cpp")
W=58
MODES=("carry","reset","frozen","reverse")
ROUNDS=540
N=28


@lru_cache(maxsize=1)
def native():
    with tempfile.TemporaryDirectory() as folder:
        lib=Path(folder)/"study.so"
        subprocess.run(["c++",*bank.field.FLAGS,str(CPP),"-o",str(lib)],check=True)
        fn=ct.CDLL(str(lib)).sustain_trials
    vec=np.ctypeslib.ndpointer(dtype=np.float64,flags=("C_CONTIGUOUS","ALIGNED"))
    fn.argtypes=[vec,ct.c_int,vec,vec,vec,ct.c_int,ct.c_int,ct.c_int,vec,ct.c_void_p]
    fn.restype=None
    return fn


def play(draw,w,mode="carry",trace=False):
    w=np.atleast_2d(w)
    g,n=draw.params.shape[:2]
    data=[np.require(x,dtype=float,requirements=["A","C"])
          for x in (w,draw.params,draw.kernels,draw.evidence)]
    if (not g or not n or not len(w) or w.shape!=(len(w),W) or draw.params.shape!=(g,n,192)
        or draw.kernels.shape!=(g,3,3,11) or draw.evidence.shape!=(g,n,bank.STEPS,6)
        or not all(np.isfinite(x).all() for x in data) or (draw.params[...,106:108]!=0.).any()
        or (draw.params[...,110:115]!=0.).any()
        or (draw.kernels[:,:,:,-1]!=draw.kernels[:,:1,:,-1]).any()):
        raise ValueError("Invalid dimensions, Ready state, measurement or response")
    # Keep only marks whose host stamp and modeled processing deadline have passed.
    camera=data[-1]=data[-1].copy()
    too_late=camera[...,1]+.00481>np.arange(bank.STEPS)/30.
    camera[...,0][too_late]=0.
    size=(len(w),g,n)
    y=np.empty((*size,bank.OUT))
    records=np.empty((*size,bank.STEPS,27)) if trace else None
    native()(data[0],len(w),*data[1:],g,n,MODES.index(mode),y,
             records.ctypes.data if trace else None)
    if not np.isfinite(y).all():
        raise ArithmeticError("Unstable flight")
    return (y,records) if trace else y


def verify():
    from .pitch_field import common_heights,streak
    t=process_time()
    draw=bank.generate(2075000,8,4)
    w=np.random.default_rng(2075002).normal(size=(4,W))
    y,records=play(draw,w,trace=True)
    np.testing.assert_array_equal(y,play(draw,w))
    assert (abs(records[...,12:15])<=34).all() and (abs(records[...,20:23])<=8).all()
    assert (abs(records[...,20:23]-records[...,15:18])[records[...,0]>0]<=4).all()
    for i,x in enumerate(w):
        np.testing.assert_array_equal(y[i],play(draw,x)[0])
        for g in range(8):
            tape=records[i,g]
            world=bank.prior.delivery.sim.Court(draw.params[g],draw.kernels[g])
            cmd=np.zeros((4,bank.STEPS,5))
            cmd[:,:,1:4]=tape[:,:,12:15]+tape[:,:,20:23]
            measured=world.advance(cmd,dense=True)
            np.testing.assert_array_equal(np.round(measured[:,:-1,-1,2:5]),tape[:,1:,6:9])
            for score,rows in zip(y[i,g],measured,strict=True):
                d=rows[:int(score[14])]
                hits=bank.field.contacts(d)
                heights=common_heights(d,bank.field)
                for k,threshold in enumerate((.045,.025,.05),1):
                    assert streak(hits,heights,threshold)==score[k]
    print("Reissued",y[...,1].size,"offers",process_time()-t,flush=True)


def fit(mode):
    if mode not in ("carry","frozen"):
        raise ValueError(mode)
    t=process_time()
    path=ROOT/(mode+".npz")
    if path.exists():
        raise FileExistsError(path)
    opt=es.Population(np.zeros(W),np.random.default_rng(2075001),sigma=.72,size=N)
    history=[]
    course=[]
    for j in range(ROUNDS):
        batch=bank.generate(2075100+j,10,3,float(np.clip((j-60)/285,0.,1.)))
        w=np.vstack([opt.mean,opt.proposals()])
        grade=play(batch,w,mode)
        score=old.fitness(grade)
        opt.update(score[1:])
        course.append(w[0].copy())
        history.append(np.r_[opt.scale,old.metric(grade)[0],np.max(score[1:])])
        if (j+1)%20==0:
            print(mode,j+1,np.mean(history[-20:],0).round(3),round(process_time()-t,2),flush=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream,params=opt.mean,stats=np.stack(history),course=np.stack(course),
                            cpu=process_time()-t)


if __name__=="__main__":
    for arg in sys.argv[1:]:
        verify() if arg=="verify" else fit(arg)
