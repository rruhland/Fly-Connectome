"""CL2002. Simulate a no-ball prefix and preserve real lane state into play."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

import numpy as np
from . import field_court as c

CPP = Path(__file__).with_name("small_excursion.cpp")
ROOT = Path("artifacts/cl2002_small_excursion")
WIDTH = 3
WAIT = 21
LENGTH = WIDTH+WAIT


@lru_cache(maxsize=1)
def runtime():
    with TemporaryDirectory() as folder:
        dll = Path(folder)/"prepared.so"
        subprocess.run(["c++",*c.FLAGS,str(CPP),"-o",str(dll)],check=True)
        lib = ct.CDLL(str(dll))
    mem = np.ctypeslib.ndpointer(dtype=np.uint8,flags=("C_CONTIGUOUS","ALIGNED","WRITEABLE"))
    result = np.ctypeslib.ndpointer(dtype=np.float64,flags=("C_CONTIGUOUS","ALIGNED","WRITEABLE"))
    lib.calibration_bytes.argtypes = []
    lib.calibration_bytes.restype = ct.c_int
    lib.absent_ball.argtypes = [mem,ct.c_int]
    lib.absent_ball.restype = None
    lib.introduce_ball.argtypes = [mem,ct.c_int,result]
    lib.introduce_ball.restype = None
    if lib.calibration_bytes()!=c.runtime().lane_bytes():
        raise RuntimeError("Incompatible court state")
    return lib


def prefix(step,n=1):
    """One rectangular calibration excursion, pitches in counts from Ready."""
    move = np.asarray(step,dtype=float)
    if move.shape!=(3,) or not np.array_equal(move,np.rint(move)) or np.max(abs(move))>4.:
        raise ValueError("Invalid calibration amplitude")
    u = np.zeros((n,LENGTH,5))
    u[:,:WIDTH,1:4] = move
    return u


def prepare(p,step,*,dense=False):
    world = c.Court(p)
    if step is None:
        return world,None,None
    u = prefix(step,world.size)
    runtime().absent_ball(world._data,world.size)
    motion = world.advance(u,dense=dense)
    runtime().introduce_ball(world._data,world.size,world.start)
    return world,u,motion


def blank(world):
    runtime().absent_ball(world._data,world.size)
