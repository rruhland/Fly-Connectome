"""Trace held marks, first descent and camera loss on the rendered desk panel."""
import numpy as np

from .capacity_score import Comparison as Drives
from .label_score import run_cli
from .plate_score import RELEASE


class Comparison(Drives):
    def waiting(self,t,k):
        super().waiting(t,k)
        t.trace = []
        observe = t.frames.track.observe

        def trace(stamp,a,b,blade):
            z = observe(stamp,a,b,blade)
            if stamp-RELEASE < .305:
                t.trace.append([round(1000*(stamp-RELEASE)),round(1000*(t.session.last-RELEASE)),
                                *[None if x is None else np.rint(x).astype(int).tolist()
                                  for x in (a,b,blade)],t.frames.track.rest is not None,
                                t.frames.track.released])
            return z
        t.frames.track.observe = trace

    def outcome(self,t,k,r):
        super().outcome(t,k,r)
        r["trace"] = t.trace
        r["blade"] = t.frames.track.blade.tolist()


if __name__=="__main__":
    run_cli(__doc__,("base",),Comparison)
