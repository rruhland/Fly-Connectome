"""Reconstruct a virtual ball and blade interval after an encoder sample arrives."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from . import field_court as court

SOURCE=Path(__file__).with_suffix(".cpp")


@lru_cache(maxsize=1)
def library():
    with TemporaryDirectory() as d:
        target=Path(d)/"observed.so"
        subprocess.run(["c++",*court.FLAGS,str(SOURCE),"-o",str(target)],check=True)
        lib=ct.CDLL(str(target))
    mem=np.ctypeslib.ndpointer(dtype=np.uint8,flags=("C_CONTIGUOUS","ALIGNED","WRITEABLE"))
    vec=np.ctypeslib.ndpointer(dtype=np.float64,flags=("C_CONTIGUOUS","ALIGNED"))
    lib.observed.argtypes=[mem,vec,ct.c_int,ct.c_int,vec]
    lib.observed.restype=None
    lib.lane_bytes.restype=ct.c_int
    if lib.lane_bytes()!=court.runtime().lane_bytes():
        raise RuntimeError("incompatible virtual court")
    return lib


class Replay:
    """Accept measured pitch angles as three relative nominal counts per frame."""
    def __init__(self,params):
        p=np.atleast_2d(np.asarray(params,dtype=float))
        self._court=court.Court(p)
        if np.any(p[:,110:115]) or np.any(p[:,107]):
            raise ValueError("expected an unexcited Ready origin")
        self.size=len(p)
        self.start=self._court.start.copy()

    def play(self,readings):
        readings=np.require(readings,dtype=float,requirements=["A","C"])
        if (readings.ndim!=3 or readings.shape[0]!=self.size or not readings.shape[1]
                or readings.shape[-1]!=3 or not np.isfinite(readings).all()
                or np.abs(readings).max()>512.):
            raise ValueError("expected bounded pitch observations in counts")
        out=np.empty((*readings.shape[:2],22,26))
        library().observed(self._court._data,readings,self.size,readings.shape[1],out)
        return out


class Stream:
    """Asynchronous receipts to consecutive completed intervals on a 30 Hz court.

    The simulation always trails the latest observed position. It never
    extrapolates forward or moves when no new reading arrives.
    """
    def __init__(self,params,activation=0.):
        self.replay=Replay(params)
        self.origin=float(activation)
        if not np.isfinite(self.origin):
            raise ValueError("missing activation time")
        self.last=0.
        self.q=np.zeros(3)
        self.j=1

    def accept(self,clock,relative):
        v=np.asarray(relative,dtype=float)
        t=float(clock)-self.origin
        if (not self.last<t<=self.last+.09 or not np.isfinite(t) or v.shape!=(3,)
                or not np.isfinite(v).all() or np.max(abs(v))>512.):
            raise ValueError("invalid observation")
        positions=[]
        while self.j/30.<=t+1.e-10:
            w=np.clip((self.j/30.-self.last)/(t-self.last),0.,1.)
            positions.append(self.q+w*(v-self.q))
            self.j+=1
        self.last,self.q=t,v.copy()
        if not positions:
            return np.empty((self.replay.size,0,22,26))
        return self.replay.play(np.broadcast_to(positions,(self.replay.size,len(positions),3)))


def resample(t,displacement):
    """Same piecewise linear interpolation as Stream, for offline evaluation."""
    t=np.asarray(t,float)
    q=np.asarray(displacement,float)
    if (t.ndim!=1 or len(t)<2 or t[0]!=0 or q.shape!=(len(t),3) or np.any(q[0])
            or (np.diff(t)<=0).any() or (np.diff(t)>.09).any() or not np.isfinite(t).all()
            or not np.isfinite(q).all()):
        raise ValueError("expected a continuous sequence starting at rest")
    end=np.arange(1,int(np.floor(t[-1]*30.+3.e-9))+1)/30.
    return np.column_stack([np.interp(end,t,y) for y in q.T])
