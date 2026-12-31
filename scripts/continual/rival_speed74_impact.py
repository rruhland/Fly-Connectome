"""Audit every numerical output of isolated fallback impact reuse on CL2063 carry 0."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter
from unittest.mock import patch

from . import rival_speed74 as engine
from .rival_speed74_bench import OUT, PROTOCOL, base


def arrays(batch):
    return [dict(shape=list(x.shape), dtype=str(x.dtype), digest=sha256(x.tobytes()).hexdigest())
            for x in batch]


def check():
    start = perf_counter()
    if not __debug__ or len(os.sched_getaffinity(0)) != 1 or base.sha(OUT/"PROTOCOL.md") != PROTOCOL:
        raise RuntimeError("Require original protocol, assertions and one CPU")
    sys.setrecursionlimit(7800)
    from . import rival_stride63 as cl
    job = cl.job
    captured = []
    with cl.court("carry") as (deck, practice, models, locked), cl.pressure.clearance.fast.enabled():
        path = job.path("carry", 0)
        ready = job.read(path)["ready"]
        with job.field.court(ready) as (env, capture), job.guard.supported() as missing:
            a = job.player("carry", practice)
            before = job.state(a)
            p = env[0].partner
            plan, solve = p._plan, p.impact.solve

            def search(*args, **kwargs):
                with patch.object(p.impact, "solve", solve):
                    return plan(*args, **kwargs)

            def fallback(*args):
                result = solve(*args)
                captured.append((tuple(x.copy() for x in args), arrays(result)))
                return result

            with patch.object(p, "_plan", search), patch.object(p.impact, "solve", fallback):
                g = job.game.launch(env, deck, 0, ready, a, models, capture, job.controller("carry"))
            actual = dict(i=0, role="carry", deck=str(job.DECK), ready=ready, game=g, before=before,
                          after=job.state(a), absent=missing, pins=locked)
            if base.identity(actual) != base.identity(job.read(path)) or not captured:
                raise ValueError("expected matching game and independent fallback solve")
            counts = Counter()
            cached = engine.impacts(p.impact, counts)
            rows = []
            for args, expected in captured:
                if arrays(cached(*args)) != expected or arrays(cached(*args)) != expected:
                    raise ValueError("changed fallback impact result")
                rows.append(dict(source=arrays(args), stock_and_both_copies=expected))
        env[2].S.M.WORLD[1].__exit__(None, None, None)
    return dict(rows=rows, counts=dict(counts), cpu=base.cpu(), wall=perf_counter()-start,
                maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                identity=base.identity(actual),
                pins=job.pins([Path(__file__), Path(engine.__file__), path, OUT/"PROTOCOL.md"]))


if __name__ == "__main__":
    report = check()
    with (OUT/"impact.json").open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")
