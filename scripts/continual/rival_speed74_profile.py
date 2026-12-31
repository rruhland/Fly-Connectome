"""CL2074 original development profiler, run before the instrumented comparison."""
from hashlib import sha256
import json
import os
import resource
import sys
from time import perf_counter

from . import court_speed_bench as base
from .rival_speed74_bench import OUT, PROTOCOL


def profile():
    begin = perf_counter()
    if not __debug__ or len(os.sched_getaffinity(0)) != 1 or base.sha(OUT/"PROTOCOL.md") != PROTOCOL:
        raise RuntimeError("Require original protocol, assertions and one CPU")
    sys.setrecursionlimit(7800)
    from . import rival_stride63 as cl
    job = cl.job
    report = dict(mode="profile", protocol=PROTOCOL, rows=[])
    with cl.court("carry") as (deck, practice, models, locked), cl.pressure.clearance.fast.enabled():
        ready = job.read(job.path("carry", 0))["ready"]
        with job.field.court(ready) as (env, capture), job.guard.supported() as missing:
            a = job.player("carry", practice)
            report.update(setup=base.cpu(), setup_wall=perf_counter()-begin)
            row = dict(i=0)
            first = len(missing)
            frames = sha256()

            def camera():
                rgb = capture()
                frames.update(rgb.tobytes())
                return rgb

            with base.measure(row, True):
                before = job.state(a)
                g = job.game.launch(env, deck, 0, ready, a, models, camera, job.controller("carry"))
                after = job.state(a)
            data = dict(i=0, role="carry", deck=str(job.DECK), ready=ready, game=g, before=before,
                        after=after, absent=missing[first:], pins=locked)
            path = job.path("carry", 0)
            expected = base.identity(job.read(path))
            if base.identity(data) != expected:
                raise ValueError("CL2063 mismatch at start 0")
            row.update(identity=expected, source=base.sha(path), score=g["returns"],
                       points=len(g["points"]), images=len(g["samples"]), rgb=frames.hexdigest(),
                       controls=sum(len(p["actions"]) for p in g["points"]))
            report["rows"].append(row)
        env[2].S.M.WORLD[1].__exit__(None, None, None)
    report.update(total=base.cpu(), wall=perf_counter()-begin,
                  maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return report


if __name__ == "__main__":
    result = profile()
    with (OUT/"profile.json").open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
