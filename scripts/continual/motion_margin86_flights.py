"""CL2086. Free, one-dimensional central returns following an assisted first impact."""
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import json
import subprocess
import tempfile
from time import process_time

import numpy as np

from . import motion_margin86 as m
from .motion_margin86_run import save


@lru_cache(maxsize=1)
def routine():
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder)/"vertical.so")
        subprocess.run(["c++","-std=c++17","-O3","-ffp-contract=off","-shared","-fPIC",
                        str(Path(__file__).with_suffix(".cpp")),"-o",path],check=True)
        fn = ct.CDLL(path).flights86
    fn.argtypes = [np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS"),ct.c_int,
                   ct.c_double,ct.c_double,np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")]
    fn.restype = None
    return fn


def counts(height, incoming, e):
    h = np.require(height, dtype=np.float64, requirements="C")
    if (h.ndim != 1 or len(h)<16 or not np.isfinite(h).all()
            or not .03 < incoming < 5. or not 0. <= e <= 1.):
        raise ValueError("Unsupported vertical flight")
    out = np.empty((len(h),3), dtype=np.int32)
    routine()(h, len(h), incoming, e, out)
    if out.min() < 0:
        raise ArithmeticError("Failed to resolve encounter")
    return out


def overall(out):
    worst = np.minimum.reduce([np.roll(out,k,axis=0).min(1) for k in (-6,0,6)])
    exact = out[:,1]
    return dict(phases=len(out), best=int(exact.max()), robust=int(worst.max()),
                reaching=[int((exact>=k).sum()) for k in (1,2,3,4,8,24)],
                all_nine=int((worst==24).sum()))


def run():
    start = process_time()
    best = json.loads((m.ROOT / "full_screen.json").read_bytes())["best"]
    result = {}
    for key, winners in best.items():
        chosen = winners["smooth"]
        limit, placement = key.split("_")
        n, i = chosen["n"], chosen["id"]
        length = m.horizon(n)
        u = m.complete(m.bank(n,limit,placement=="center")[0][i:i+1],n)
        solver = np.concatenate([u,np.tile(u[:,-length:],(1,int(np.ceil(225/length)),1))],axis=1)
        cases = {}
        for arm in m.BODIES:
            for tool in ("rigid","A","B","C","D"):
                trace = m.replay(solver,arm,2*length,tool)[0]
                before, after = np.split(trace,2)
                if abs(before[:,3]-after[:,3]).max()>.00005:
                    raise ValueError("Insufficiently repeated height trace")
                cases[arm+"_"+tool] = {str(e):overall(counts(after[:,3],m.GRAVITY*n/240,e))
                                      for e in (.60,.65,.70,.75)}
        result[key] = cases
    save("flights.json",result)
    print("Vertical CPU seconds", round(process_time()-start,3))


if __name__ == "__main__":
    run()
