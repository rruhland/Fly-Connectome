"""CL2015. Compare the previously learned low and ordinary drives for smaller lateral cues."""
from pathlib import Path
import sys

import numpy as np

from . import rival_window_trial as main, rally_rebuild_score as old
from . import rally_pursuit as launch, packet_revision as optics
from .rival_window_trial import ROOT, PANELS, actor, match, prior

PLAN = ROOT/"MEDIAL.md"
OUT = ROOT/"medial.json.gz"


def active(f):
    return abs(f[0]) < .18


def issue(models, bank, f, reference, limits, revision, strength, speed):
    home, library, _ = models
    z = library.low.code(f)
    low = launch.front.approach(z, reference, limits)
    extra = actor.command(low, z, limits[0], speed, strength, np.sign(f[0]))
    ordinary = old.replay(bank, f, revision, home, limits)
    rejoin = launch.join(ordinary, reference-home, limits[0])
    return dict(low=low, powered=extra, rejoin=rejoin)


def trial():
    files = {Path(__file__), PLAN, *old.source.TRAIN}
    files.update(Path(m.__file__) for m in (main, old, old.source, old.ordinary, actor, launch, launch.front, optics))
    models = prior.context(files)
    bank = (*old.source.bank(), None)
    records = {}
    with match.native(files) as court:
        for panel in PANELS:
            path = ROOT/f"{panel}.json.gz"
            files.add(path)
            base = old.read(path)
            assert old.pins(base["pins"])==base["pins"]
            speed = np.array(base["speed"])
            inputs = {tuple(r["index"]):r for r in base["rows"] if active(r["f"])}
            rows = []
            for (_, _, cut), p, t, m, _ in main.cases(panel, files):
                key = m["i"], m["p"], m["j"]
                if key not in inputs:
                    continue
                r = inputs.pop(key)
                b = m["trial"]
                f, ref = np.array(r["f"]), np.array(b["ref"])
                revision = m["r"]["revision"]
                delta, weight = optics.change(p["obs"][t][1], p["obs"][t+4][1])
                np.testing.assert_array_equal(delta, revision["delta"])
                assert weight==revision["weight"]
                stock = main.policy.motor.motion.approach(np.array(r["code"]), ref, court.limits, lag=1.5)
                arms = dict(stock=stock, **issue(models, bank, f, ref, court.limits, revision,
                                                  r["strength"]["carry"], speed))
                result = court.run(cut, {k:match.env.fixed(u) for k,u in arms.items()})
                assert result["stock"]==r["result"]["stock"]
                rows.append(dict(index=key, f=f.tolist(), result=result, native=r["native"], n=r["n"]))
                print(panel, key, *[int(g["grades"][0]["win"]) for g in result.values()], flush=True)
            assert not inputs
            records[panel] = rows
        match.store(OUT, files, panels=records, checks=court.checks)


if __name__=="__main__":
    sys.setrecursionlimit(7500)
    trial()
