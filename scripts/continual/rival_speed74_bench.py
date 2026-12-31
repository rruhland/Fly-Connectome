"""Measure serial complete CL2063 development games. Files remain read-only."""
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter
from unittest.mock import patch

from . import court_speed_bench as base

OUT = Path("artifacts/cl2074_rival_speed")
PROTOCOL = "a93850fc60d014a89cc2abbb160a99a2bae8d0463256abc5c5ae0912e5919d68"


def encode(value):
    """Canonical byte representation for the numerical audit."""
    if hasattr(value, "tobytes") and hasattr(value, "shape"):
        return [str(value.dtype), list(value.shape), value.tobytes().hex()]
    return vars(value)


@contextmanager
def audit(env, capture, row):
    """Observe actual frames, the partner's numerical results and each active physics step."""
    arena, res, _, roi = env[:4]
    cam = res[0]
    p = arena.partner
    fixture = p.flight._window.__self__
    plan, step, full, crop = p._plan, arena._contacts, cam.capture, roi.ROI.Camera.crop
    active, images, overhead, results = sha256(), sha256(), sha256(), sha256()
    calls = Counter()
    prior = fixture.checked, fixture.candidates, len(fixture.blocks)

    def see(rgb):
        # Both fixed views share the same contiguous, bottom-up backing store.
        import numpy as np
        raw = np.concatenate((rgb["left"][::-1], rgb["right"][::-1]), axis=1)
        images.update(raw.tobytes(order="C"))
        return rgb

    def stereo():
        calls["wide"] += 1
        return see(full())

    def partial(camera, regions):
        calls["roi"] += 1
        return see(crop(camera, regions))

    def lens():
        calls["overhead"] += 1
        rgb = capture()
        overhead.update(rgb.tobytes())
        return rgb

    def searched(*args, **kwargs):
        calls["plan"] += 1
        output = plan(*args, **kwargs)
        record = output, p.qualified, p.target, p.requests[-1]
        results.update(json.dumps(record, default=encode, allow_nan=False, sort_keys=True).encode())
        return output

    def contacted(*args):
        calls["active"] += 1
        d = arena.data
        for v in (d.qpos, d.qvel, d.qacc, d.ctrl, d.xfrc_applied):
            active.update(v.tobytes())
        return step(*args)

    with (patch.object(p, "_plan", searched), patch.object(arena, "_contacts", contacted),
          patch.object(cam, "capture", stereo), patch.object(roi.ROI.Camera, "crop", partial)):
        yield lens
    blocks = fixture.blocks[prior[2]:]
    row["audit"] = dict(active=active.hexdigest(), stereo=images.hexdigest(), rgb=overhead.hexdigest(),
                        plan=results.hexdigest(), calls=dict(calls), candidates=fixture.candidates-prior[1],
                        checked=fixture.checked-prior[0], blocks=base.fingerprint(blocks))


def changed(factory):
    """A diagnostic change to one issued command based only on public receipts."""
    def build(*args):
        agent = factory(*args)
        command = agent.step
        n = 0

        def step(receipt, *args):
            nonlocal n
            u = command(receipt, *args)
            if receipt:
                n += 1
                if n == 3:
                    u = u.copy()
                    u[0] += .08 if u[0] <= 0 else -.08
            return u

        agent.step = step
        return agent
    return build


def trial(job, env, capture, inputs, missing, n, label, counts, reference, branch=False):
    deck, practice, models, locked, ready = inputs
    a = job.player("carry", practice)
    factory = job.controller("carry")
    if branch:
        factory = changed(factory)
    rows = []
    for i in range(n):
        row = dict(i=i)
        first, prior = len(missing), counts.copy()
        with audit(env, capture, row) as camera, base.measure(row, False):
            before = job.state(a)
            g = job.game.launch(env, deck, i, ready, a, models, camera, factory)
            after = job.state(a)
        data = dict(i=i, role="carry", deck=str(job.DECK), ready=ready, game=g, before=before,
                    after=after, absent=missing[first:], pins=locked)
        path = job.path("carry", i)
        source = job.read(path)
        if branch:
            s = source["game"]["points"][0]
            t = next(k for k in range(len(s["obs"])) if sum(x[0] for x in s["obs"][:k+1]) == 3)
            pt = g["points"][0]
            for key, stop in (("obs", t+1), ("actions", t)):
                if base.fingerprint(s[key][:stop]) != base.fingerprint(pt[key][:stop]):
                    raise ValueError("premature divergence")
            if s["actions"][t] == pt["actions"][t]:
                raise ValueError("no command difference")
            row["first_change"] = t
        elif base.identity(data) != base.identity(source):
            raise ValueError(f"CL2063 mismatch at start {i}")
        row.update(identity=base.identity(data), source=base.sha(path), score=g["returns"],
                   points=[p["reason"] for p in g["points"]], images=len(g["samples"]),
                   controls=sum(len(p["actions"]) for p in g["points"]), cache=dict(counts-prior))
        signature = row["audit"], row["identity"]
        if reference.setdefault((branch, i), signature) != signature:
            raise ValueError(f"numerical discrepancy at {label} {i}")
        print(label, i, row["score"], round(row["cpu"], 3), row["cache"], flush=True)
        rows.append(row)
    return rows


def compare():
    begin = perf_counter()
    if not __debug__ or len(os.sched_getaffinity(0)) != 1 or base.sha(OUT/"PROTOCOL.md") != PROTOCOL:
        raise RuntimeError("Require original protocol, assertions and one CPU")
    sys.setrecursionlimit(7800)
    from . import rival_stride63 as cl, rival_speed74 as engine
    job = cl.job
    report = dict(protocol=PROTOCOL, trials={})
    trials, reference = report["trials"], {}
    with cl.court("carry") as history, cl.pressure.clearance.fast.enabled():
        ready = job.read(job.path("carry", 0))["ready"]
        inputs = (*history, ready)
        with job.field.court(ready) as (env, capture), job.guard.supported() as missing:
            report.update(setup=base.cpu(), setup_wall=perf_counter()-begin)
            print("setup", report["setup"], flush=True)

            def play(name, camera, counts, branch=False):
                trials[name] = trial(job, env, camera, inputs, missing, 1 if branch else 2,
                                     name, counts, reference, branch)

            play("initial", capture, Counter())
            play("branch_original", capture, Counter(), True)
            with engine.enabled(env, capture) as (camera, counts):
                for name in ("fill", "warm", "repeat"):
                    play(name, camera, counts)
                play("branch", camera, counts, True)
                play("branch_repeat", camera, counts, True)
            report.update(cache=dict(counts))
            play("original", capture, Counter())
        env[2].S.M.WORLD[1].__exit__(None, None, None)
    report.update(total=base.cpu(), wall=perf_counter()-begin,
                  maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  pins=job.pins([Path(__file__), Path(engine.__file__), Path(base.__file__),
                                 OUT/"PROTOCOL.md", cl.ROOT/"lock.json", cl.ROOT/"sources.json.gz",
                                 cl.ROOT/"carry-0.json.gz", cl.ROOT/"carry-1.json.gz"]))
    print(report["total"], flush=True)
    return report


if __name__ == "__main__":
    result = compare()
    with (OUT/"comparison.json").open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
