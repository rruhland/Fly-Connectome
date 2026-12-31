"""CL1953. Stateful batch simulator for offline counterfactuals, never a controller.

One update takes the issued absolute targets (five counts from synthetic Ready).
The returned samples are for the renderer, encoder emulator and scorer only.
"""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

CPP = Path(__file__).with_suffix(".cpp")
FLAGS = ("-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", "-shared")
TIME, Q, FACE, NORMAL, BALL, VELOCITY = 0, slice(1,6), slice(6,9), slice(9,12), slice(12,15), slice(15,18)
FLEX, LIVE, NUMBER, LIFT, RADIUS, CLOSING, APPARENT, FREE_Z = range(18,26)
STEP = 2*np.pi/4096


@lru_cache(maxsize=1)
def runtime():
    with TemporaryDirectory() as folder:
        dll = Path(folder)/"court.so"
        subprocess.run(["c++", *FLAGS, str(CPP), "-o", str(dll)], check=True)
        lib = ct.CDLL(str(dll))
    mem = np.ctypeslib.ndpointer(dtype=np.uint8, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))
    vector = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    lib.lane_bytes.argtypes = []
    lib.lane_bytes.restype = ct.c_int
    lib.begin_lanes.argtypes = [mem, vector, ct.c_int, vector]
    lib.begin_lanes.restype = None
    lib.move_lanes.argtypes = [mem, vector, ct.c_int, ct.c_int, ct.c_int, vector]
    lib.move_lanes.restype = None
    return lib


def config(params, *, law=None, responses=None):
    """Expand CL1294 parameters. Responses have absolute settled gains.

    Index response by negative increment, positive after decrease, positive at
    the opening, then shoulder/elbow/wrist, then step knot (0..8). All three
    modes must agree on the last knot. Supply a coherent initial pose.
    """
    params = np.asarray(params, dtype=float)
    if params.shape not in ((142,), (144,), (192,)):
        raise ValueError("expected a disk configuration")
    p = np.zeros(192)
    p[:len(params)] = params
    if law is not None:
        p[109], p[142], p[143] = law
    if responses is not None:
        w = np.asarray(responses, dtype=float)
        if w.shape!=(3,3,9) or np.any(w[:,:,8]!=w[:1,:,8]):
            raise ValueError("expected three step responses with shared asymptotes")
        p[31:58] = w[0].ravel()
        p[144:] = (w[1:,:,:8]-w[:1,:,:8]).ravel()
    return p


def stationary(params, position, velocity=(0,0,0), spin=(0,0,0), *, tilt=None):
    """Release over a level Ready with no earlier motion. Absolute coordinates
    here are metres from the Ready face center, before subtracting ball radius.
    """
    p = config(params)
    if tilt is not None:
        p[108] = tilt
    p[107] = 0
    p[110:115] = 0
    p[115:118], p[118:121], p[138:141] = position, velocity, spin
    ready = p[:5]
    a = -np.cumsum(ready[1:4])
    k = np.array([0., 0., 1.])
    l = np.array([np.cos(ready[0]), -np.sin(ready[0]), 0.])
    v = np.cross(k, l)
    basis = [*np.eye(3),l,v]
    for t in a:
        basis.extend([v*np.cos(t)+k*np.sin(t),k*np.cos(t)-v*np.sin(t)])
    b = basis[-1]
    basis.extend([l*np.cos(ready[4])+b*np.sin(ready[4]), b*np.cos(ready[4])-l*np.sin(ready[4])])
    x,y,z = n = p[6:31:2] @ np.array(basis)
    h = np.hypot(x,z)
    p[121:124] = np.cos(p[108])*n+np.sin(p[108])*np.array([-y*x/h,h,-y*z/h])
    p[124:128] = 0
    p[131:133] = p[136:138] = 0
    return p


class Court:
    """Independent, forkable lanes. No public controller has access to this object."""
    def __init__(self, params):
        p = np.require(np.atleast_2d(params), dtype=float, requirements=["C","A"])
        if (p.ndim!=2 or not len(p) or p.shape[1]!=192 or not np.isfinite(p).all()
                or (np.diff(p[:,58:106:4],axis=1)<=0).any() or (p[:,58]!=0).any()
                or (p[:,[128,133,109]]<=0).any() or (p[:,109]>=1).any()
                or (p[:,141:144]<0).any()):
            raise ValueError("invalid setup")
        self.size = len(p)
        lib = runtime()
        self._data = np.empty((self.size,lib.lane_bytes()),np.uint8)
        self.start = np.empty((self.size,26))
        lib.begin_lanes(self._data,p,self.size,self.start)

    def fork(self, indices=None):
        result = object.__new__(Court)
        index = slice(None) if indices is None else np.atleast_1d(indices)
        if indices is not None and (not index.size or index.ndim!=1 or index.dtype.kind not in 'biu'):
            raise ValueError('invalid lane selection')
        result._data = self._data[index].copy(order="C")
        result.start = self.start[index].copy()
        if result._data.ndim!=2 or not len(result._data):
            raise ValueError("empty or ambiguous lane selection")
        result.size = len(result._data)
        return result

    def advance(self, commands, *, dense=False):
        """(lanes,ticks,5) counts -> (lanes,ticks,[22,]26) simulation samples.

        With dense=False the sample ends the interval and includes the last
        accepted impact in this interval if any. Request dense for hit timing.
        """
        u = np.require(commands,dtype=float,requirements=["C","A"])
        if (u.ndim!=3 or u.shape[0]!=self.size or u.shape[-1]!=5
                or not u.shape[1] or not np.isfinite(u).all()):
            raise ValueError("invalid issued references")
        out = np.empty((*u.shape[:2],22 if dense else 1,26))
        runtime().move_lanes(self._data,u,self.size,u.shape[1],int(bool(dense)),out)
        return out if dense else out[:,:,0,:]

    def step(self, commands, *, dense=False):
        u = np.asarray(commands)
        if u.shape!=(self.size,5):
            raise ValueError("step expects one issued reference per lane")
        return self.advance(u[:,None,:],dense=dense)[:,0]


def contacts(dense):
    """Per-lane CL1549 hit rows. Rise from impact to the next impact or loss."""
    samples = np.asarray(dense).reshape(-1,26)
    ids = np.flatnonzero(samples[:,CLOSING]>0)
    end = next(iter(np.flatnonzero(samples[:,LIVE]==0)),len(samples)-1)
    result = np.empty((len(ids),7))
    for k,i in enumerate(ids):
        stop = ids[k+1] if k+1<len(ids) else end
        s = samples[i]
        z = s[BALL][-1]
        rise = samples[i+1:stop+1,FREE_Z].max(initial=z)-z
        result[k] = s[LIFT],rise,s[RADIUS],s[TIME],z,s[CLOSING],s[APPARENT]
    return result
