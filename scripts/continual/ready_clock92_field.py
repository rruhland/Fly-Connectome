"""Offline-only responsive field. Preserve CL2087 boundaries and encoder history."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import joint_clock87 as rig

CPP = Path(__file__).with_name("ready_clock92.cpp")


def source():
    change = rig.earlier.once
    code = rig.source()
    code = change(code, "bool preparing) {",
                  "bool preparing, int from=1, int through=22, double previous=0.) {")
    code = change(code, "motor.begin(u);", "if(preparing)motor.begin(u);")
    code = change(code, "double prior_phase=0.;", "double prior_phase=previous;")
    code = change(code, "for(int k=1;k<=22;k++){", "for(int k=from;k<=through;k++){")
    code = change(code, "        j++;", "        if(through==22) j++;")
    return code+"\n"+CPP.read_text()


@lru_cache(maxsize=1)
def library():
    lib = rig.blade.compile_source(source())
    mem = np.ctypeslib.ndpointer(dtype=np.uint8, flags=("C_CONTIGUOUS","ALIGNED","WRITEABLE"))
    vec = rig.blade.ARRAY
    lib.bytes92.argtypes = []
    lib.reset92.argtypes = [mem, vec, vec, ct.c_int, vec]
    lib.accept92.argtypes = [mem, ct.c_double, vec]
    lib.read92.argtypes = [mem, ct.c_double,ct.c_int,vec,vec]
    return lib


class Field:
    """Start at the original settled neutral. Timestamps are seconds from release."""
    def __init__(self, params, *, law=None, tool="legacy"):
        p = rig.vector(params)
        if (p.shape != (192,) or not np.isfinite(p).all() or np.any(p[106:108])
                or np.any(p[110:115]) or np.any(p[124:128]) or np.any(p[[131,132,136,137]])):
            raise ValueError("Expected a settled neutral release")
        rig.c.Court(p)
        self.lib = library()
        self.mem = np.empty(self.lib.bytes92(),np.uint8)
        self.start = np.empty((1,26))
        self.when = 0.
        self.samples = np.empty((6601,26))
        self.count = 0
        self.law = rig.body.bodies()["coupled"] if law is None else law
        kind = rig.NAMES.index(tool)-1
        if self.mem.ctypes.data%8 or self.lib.reset92(self.mem,p,rig.body._law(self.law),kind,self.start):
            raise ValueError("Invalid event field")
        self.samples[0] = self.start[0]

    def receive(self, ack, pitch):
        u = rig.vector(pitch)
        if (u.shape != (3,) or not np.all(np.abs(u)<=34.) or not np.all(u==np.rint(u))
                or self.lib.accept92(self.mem,ack,u)):
            raise ValueError("Invalid simulated receipt")

    def read(self, now):
        """Return the encoder at sample time and all completed field samples."""
        if not self.when<=now<=10.:
            raise ValueError("Invalid sample clock")
        out = self.samples[self.count+1:]
        encoder = np.empty(3)
        size = self.lib.read92(self.mem,now,len(out),out,encoder)
        if size<0 or not np.isfinite(encoder).all() or not np.isfinite(out[:size]).all():
            raise ValueError("Invalid simulated response")
        self.count += size
        self.when = now
        return encoder,self.samples[:self.count+1]
