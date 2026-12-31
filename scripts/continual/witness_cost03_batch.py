"""CL2103. Optional single-process CAD batch and bounded contact indexing."""
from collections import Counter
from contextlib import contextmanager
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
from unittest.mock import patch

import numpy as np

SOURCE = Path(__file__).with_suffix(".cpp")


@lru_cache(maxsize=1)
def build():
    import mujoco
    if mujoco.__version__!="3.17.0":
        raise RuntimeError("Unsupported MuJoCo")
    pkg = Path(mujoco.__file__).parent
    work = TemporaryDirectory(prefix="witness03-")
    shared = Path(work.name)/"distances.so"
    subprocess.run(["c++","-std=c++17","-O3","-ffp-contract=off","-shared","-fPIC",
                    "-I",str(pkg/"include"),str(SOURCE),str(pkg/"libmujoco.so.3.17.0"),
                    f"-Wl,-rpath,{pkg}","-o",str(shared)],check=True)
    library = ct.CDLL(str(shared))
    fn = library.distances
    ptr = ct.c_void_p
    fn.argtypes = [ptr,ptr,ptr,ct.c_int,ct.c_int,ct.c_double,ptr,ptr,ptr]
    fn.restype = ct.c_int
    return fn,work


class Batch:
    def __init__(self,cad):
        self.cad = cad
        self.model = m = cad.model
        arm = cad.arm
        self.arms = len(arm.first)
        pairs = list(zip(arm.first,arm.second,strict=True))
        self.labels = [(arm.labels[i],arm.labels[j]) for i,j in pairs]
        for i in cad.moving:
            for j in cad.surfaces:
                pairs.append((i,j))
                self.labels.append((m.geom(i).name,m.geom(j).name))
        self.pairs = np.ascontiguousarray(pairs,dtype=np.int32)
        self.ids = np.empty(len(pairs),np.int32)
        self.values = np.empty(len(pairs),np.float64)
        self.calls = ct.c_int()
        self.call = build()[0]

    def calculate(self,d,horizon):
        if d.model is not self.model or d.qpos.dtype!=np.float64:
            raise RuntimeError("Unexpected detailed shadow")
        n = self.call(self.model._address,d._address,self.pairs.ctypes.data,
                      self.arms,len(self.labels),horizon,self.ids.ctypes.data,
                      self.values.ctypes.data,ct.byref(self.calls))
        if n<0 or n>len(self.labels):
            raise ValueError("Invalid shadow shape or horizon")
        return [(*self.labels[i],float(v)) for i,v in zip(self.ids[:n],self.values[:n],strict=True)]


def contacts(seq):
    # Synchronous native queries are read-only until the iterator returns.
    return map(seq.__getitem__, range(len(seq)))


@contextmanager
def enabled(*,audit=False):
    import mujoco
    from scripts.experimental import tt37_opponent_audit as judge
    expected = {
        "tt37_opponent_audit.py":"ba346c0a010832e7f7371d2d6e0d787a067c2305d9289443c13ba35a8f5a02fb",
        "tt29_arm_clearance.py":"ef213f3ee1c5d25b6e0fa2c6dd717fb95a5aa933f8f2c725ec348f7a51038742"}
    for name,h in expected.items():
        if sha256(Path(judge.__file__).with_name(name).read_bytes()).hexdigest()!=h:
            raise ValueError("Different shadow definition")
    sequence = mujoco._structs._MjContactList
    if mujoco.__version__!="3.17.0" or hasattr(sequence,"__iter__"):
        raise RuntimeError("A stock witness in a dedicated process is required")
    stock = judge.CourtClearance.distances
    tables = {}
    counts = Counter()

    def query(cad,d,*,horizon):
        if cad.arm is None or horizon!=.025 or cad.model.ngeom>512:
            counts["fallback"] += 1
            return stock(cad,d,horizon=horizon)
        if cad not in tables:
            tables[cad] = Batch(cad)
        table = tables[cad]
        result = table.calculate(d,horizon)
        counts.update(samples=1,distances=table.calls.value,returns=len(result))
        if audit:
            ref = list(stock(cad,d,horizon=horizon))
            if [(a,b,v.hex()) for a,b,v in result]!=[(a,b,v.hex()) for a,b,v in ref]:
                raise ValueError(("Shadow distance mismatch",result,ref))
            counts["compared"] += 1
        return iter(result)

    with (patch.object(judge.CourtClearance,"distances",query),
          patch.object(sequence,"__iter__",contacts,create=True)):
        yield counts
