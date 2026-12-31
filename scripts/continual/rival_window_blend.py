"""CL2015. Check the short-reach rule and frozen strength on every medial cue."""
from pathlib import Path
import sys

import numpy as np

from . import rival_window_offset as fitted, rival_window_live as live
from .rival_window_medial import ROOT, PANELS, actor, match, old, main

PLAN = ROOT/"BLEND.md"
OUT = ROOT/"blend.json.gz"


def prepare(practice, files):
    files.update([Path(__file__), PLAN, Path(fitted.__file__), Path(live.__file__),
                  Path(actor.__file__), Path(main.policy.motor.__file__), main.live.PRACTICE])
    with np.load(main.live.PRACTICE) as p:
        direction = fitted.direction(fitted.response(p))
    speed = actor.learned_speed(practice.effect, main.policy.motor.SCALE)
    return live.Strike(speed, direction)


def trial():
    files = {Path(main.__file__), Path(main.prior.__file__), fitted.OUT}
    models = main.prior.context(files)
    actor_model = prepare(models[-1], files)
    offsets = old.read(fitted.OUT)
    assert offsets["pins"]==old.pins(offsets["pins"])
    np.testing.assert_array_equal(actor_model.offset, offsets["offset"])
    records = {}
    with match.native(files) as court:
        for panel in (*PANELS,"prior"):
            rows = []
            known = {}
            if panel!="prior":
                path = ROOT/f"{panel}.json.gz"
                files.add(path)
                known = {tuple(r["index"]):r for r in old.read(path)["rows"]}
                cases = main.cases(panel, files)
            else:
                cases = match.history.cases(files)
            carry = actor.Memory()
            game = None
            for case in cases:
                (_, _, cut), p, t, m, _ = case
                key = m["i"],m["p"],m["j"]
                if game!=m["i"]:
                    reset = actor.Memory()
                    game = m["i"]
                sample = main.issue(case,models,court,panel in ("earlier","next"),
                                    actor_model.speed,carry,reset)
                if sample is None:
                    continue
                r, u = sample
                f = np.asarray(r["f"])
                previous = known.pop(key) if panel!="prior" else None
                if previous is not None:
                    assert r["strength"]==previous["strength"]
                if live.active(f):
                    code, ref = np.asarray(r["code"]), np.asarray(m["trial"]["ref"])
                    actions = dict(stock=u["stock"])
                    for name in live.ROLES:
                        actions[name] = actor_model.issue(u["stock"], code, f, ref, court.limits,
                                                          r["strength"][name])
                    grades = court.run(cut, {k:match.env.fixed(v) for k,v in actions.items()})
                    native = p["placements"]["delivered"][m["j"]]["near_landed"]
                    assert grades["stock"]["grades"][0]["win"]==native
                    if previous is not None:
                        assert previous["result"]["stock"]==grades["stock"]
                        before = previous["result"]["brief"]
                        if f[2]<.40:
                            before = next(v["result"]["combined"] for v in offsets["panels"][panel]
                                          if tuple(v["index"])==key)
                        assert before==grades["carry"]
                    rows.append(dict(**r, result=grades, native=native))
                    print(panel,key,*[int(x["grades"][0]["win"]) for x in grades.values()],flush=True)
                value = next((z for _,x,*_ in p["obs"][t:t+75] if (z:=actor.depth(x)) is not None), None)
                carry.record(f, value)
                reset.record(f, value)
            assert not known
            records[panel] = rows
        match.store(OUT, files, panels=records, checks=court.checks)


if __name__=="__main__":
    sys.setrecursionlimit(7500)
    trial()
