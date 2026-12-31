"""CL2103. Exclusive CPU accounting on one worker without nested double counts."""
from collections import Counter
from contextlib import contextmanager, ExitStack, nullcontext
from functools import wraps
import json
from pathlib import Path
import os
from time import perf_counter, process_time_ns
from unittest.mock import patch
import sys

from . import court_speed_bench as base

ROOT = Path("artifacts/cl2103_witness_cost")
PLAN = ROOT/"PROTOCOL.md"


class Meter:
    def __init__(self):
        self.stack = []
        self.cpu = Counter()
        self.calls = Counter()

    @contextmanager
    def section(self, name):
        prior = len(self.stack)
        self.stack.append([name,0])
        start = process_time_ns()
        try:
            yield
        finally:
            elapsed = process_time_ns()-start
            label, nested = self.stack.pop()
            if label != name or prior != len(self.stack):
                raise RuntimeError("Expected single-threaded nested calls")
            if self.stack:
                self.stack[-1][1] += elapsed
            self.cpu[name] += elapsed-nested
            self.calls[name] += 1

    def wrap(self, name, fn):
        @wraps(fn)
        def wrapped(*args,**kwargs):
            with self.section(name):
                return fn(*args,**kwargs)
        return wrapped

    def report(self):
        if self.stack:
            raise RuntimeError("Unfinished timing scope")
        return {k:dict(cpu=n*1.e-9,calls=self.calls[k]) for k,n in self.cpu.most_common()}


@contextmanager
def instruments(arena,capture,play=False):
    from scripts.experimental import tt29_rally_physics as court, tt546_public_roi as roi
    from scripts.experimental import tt2140_rebound_search as search
    from . import rival_clearance as clearance, rival_games_native as game
    p = arena.partner
    guard = p.flight._window.__self__
    meter = Meter()
    hooks = [(arena,"exchange","control"),(arena,"_aerodynamics","forces"),
             (arena,"_contacts","active_contacts"),(p,"advance","opponent_control"),
             (p,"_plan","opponent_other"),(p.impact,"solve","impact_rollouts"),
             (p.impact,"verify_approach","approach"),(guard,"collision","stand"),
             (search,"coarse","rank"),(court.RallyArena,"_aerodynamics","arm_and_ball"),
             (clearance.Inspector,"distances","clearance")]
    if play:
        hooks.extend([(roi.Observer,"step","tracking"),(roi.Camera,"capture","stereo"),
                      (game.View,"step","player")])
    with ExitStack() as stack:
        for obj,key,name in hooks:
            stack.enter_context(patch.object(obj,key,meter.wrap(name,getattr(obj,key))))
        with meter.section("other"):
            yield meter,meter.wrap("overhead",capture)


def verified(app,i,proof,checks):
    reference = json.loads((app.ROOT/"carry.json").read_bytes())["rows"][i]
    clearance = json.loads((app.ROOT/"clearance-carry.json").read_bytes())["rows"][i]
    if base.fingerprint(reference["points"])!=base.fingerprint(proof):
        raise ValueError("Native witness changed")
    if base.fingerprint(clearance["points"])!=base.fingerprint(checks):
        raise ValueError("Shadow result changed")
    return base.fingerprint([proof,checks])


@contextmanager
def court(app,ready,files):
    from . import rival_clearance as native
    w,far,stand,stock = native.describe(files)
    cameras = app.job.game.cameras
    with (app.pressure.monitor(files) as checks,stand.arena_context(),w.G.S.C.speed.fast_court(),
          w.W.court(ready) as (arena,_),patch.object(w.N,"S",far),w.N.course(arena),
          w.G.S.C.NEAR.local.partner.enabled([]),cameras.capture.lens(arena) as capture):
        stock.geometry(arena.model,"stock")
        arena.max_steps = 1000000
        yield w,arena,capture,checks


def archive(app,n,files):
    from scripts.experimental import tt462_streak_witness as oracle
    files.update({app.DECK,app.ROOT/"carry.json",app.ROOT/"clearance-carry.json",
                  Path(oracle.__file__),Path(app.__file__),Path(app.pressure.__file__),
                  Path(app.proof.witness.__file__),Path(app.proof.witness.check.__file__)})
    deck = json.loads(app.DECK.read_bytes())["deck"]
    rows = []
    for i in range(n):
        path = app.ROOT/f"carry-{i}.json.gz"
        files.add(path)
        data = app.job.read(path)
        if data["i"]!=i or data["role"]!="carry" or data["deck"]!=str(app.DECK):
            raise ValueError("Unexpected development tape")
        for j,pt in enumerate(data["game"]["points"]):
            if (pt["card"],pt["shot"])!=oracle.required_serve(deck,i,j):
                raise ValueError("Serve mismatch")
        rows.append(data)
    return rows


def profile(app,files,play):
    rows = archive(app,2,files)
    ready = rows[0]["ready"]
    reports = []
    with ExitStack() as stack:
        if play:
            deck,practice,models,locked = stack.enter_context(app.court("carry"))
            stack.enter_context(app.pressure.clearance.fast.enabled())
            env,capture = stack.enter_context(app.job.field.court(ready))
            absent = stack.enter_context(app.job.guard.supported())
            actor = app.job.player("carry",practice)
            arena = env[0]
        else:
            w,arena,capture,checks = stack.enter_context(court(app,ready,files))
        setup = base.cpu()
        print("setup",setup,flush=True)
        for i,data in enumerate(rows):
            game = data["game"]
            t = base.cpu()
            with instruments(arena,capture,play) as (meter,camera):
                if play:
                    actual = app.job.game.launch(env,deck,i,ready,actor,models,camera,app.job.controller("carry"))
                else:
                    proof = app.proof.witness.repeat(w,arena,game,camera)
            seconds = base.cpu()-t
            if play:
                def key(g):
                    return base.identity(dict(game=g))
                if (key(actual)!=key(game) or app.job.state(actor)!=data["after"] or absent!=data["absent"]):
                    raise ValueError("Public observations, actions or memory changed")
                fingerprint = key(actual)
                absent.clear()
            else:
                fingerprint = verified(app,i,proof,checks)
                checks.clear()
            entry = dict(i=i,cpu=seconds,steps=sum(len(p["actions"]) for p in game["points"]),
                         offers=sum(p["offers"] for p in game["points"]),identity=fingerprint,
                         sections=meter.report())
            print(entry,flush=True)
            reports.append(entry)
    if play:
        env[2].S.M.WORLD[1].__exit__(None,None,None)
    return dict(rows=reports,setup=setup)


def main():
    start = perf_counter()
    sys.setrecursionlimit(8000)
    if not __debug__ or os.sched_getaffinity(0) not in ({2},{4}) or os.nice(0)<15:
        raise RuntimeError("Expected assertions, CPU 2 or 4 and nice 15")
    from . import rival_field77 as app
    mode, = sys.argv[1:]
    if mode not in ("play","witness"):
        raise ValueError(mode)
    files = {Path(__file__),Path(base.__file__),PLAN}
    result = profile(app,files,mode=="play")
    result.update(cpu=base.cpu(),wall=perf_counter()-start,pins=app.job.pins(files))
    with (ROOT/f"{mode}.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
