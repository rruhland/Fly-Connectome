"""CL2016. Repeat the public pressure command parity check with the selected arm."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys

import numpy as np

from . import rival_floor_reissue as check, rival_cushion_live as live
from . import rival_cushion_trial as trial
from .rival_floor_reissue import aim, job, PRESSURE
from .rival_cushion_trial import ROOT, metrics, native

OUT = ROOT/"reissue.json"


def compare(optical, limits, previous, name):
    # CL2010's reissue checker calls the comparator arm 'rim'.
    assert name == "rim"
    return live.policy.Lift(optical, limits, previous, live.ROLE)


def run():
    from . import intercept_games as study
    files = {Path(__file__), aim.PRACTICE, Path(aim.__file__), Path(study.__file__),
             Path(job.__file__), Path(job.guard.__file__), Path(check.__file__)}
    assert trial.selected(files) == live.ROLE
    optical = live.library(files)
    models = live.policy.live.pressure.base.library(files, "settle")
    with np.load(aim.PRACTICE) as data:
        acquired = models, aim.train(data), "learned"
    panels = {}
    # Only change the checker's independent comparison formula. The actual
    # arm still uses public cues, pressure, original revision and recovery.
    adapter = SimpleNamespace(hold=SimpleNamespace(controller=compare))
    with study.context(), job.guard.supported(), patch.object(check, "live", adapter):
        for panel in ("next", "earlier"):
            data = metrics.trial.checked(ROOT/f"{panel}.json.gz", files)
            records = {tuple(r["index"]): dict(count=r["count"], results={"rim": r["results"][live.ROLE]})
                       for r in data["rows"]}
            player = job.player("original", None)
            rows = []
            for i in range(24):
                old = native.read(PRESSURE/f"{panel}-{i}.json.gz")
                actor = live.Controller(player, acquired, optical)
                assert old["before"] == job.state(player)
                actor.begin((-1, 1)[i % 2])
                rows.append(check.replay(actor, old["game"], i, records))
                assert old["after"] == job.state(player)
            assert not records
            panels[panel] = rows
            print(panel, sum(r["total"] for r in rows), sum(r["corrected_window"] for r in rows),
                  max(r["peak"] for r in rows), native.cpu(), flush=True)
    with OUT.open("x") as f:
        json.dump(dict(panels=panels, pins=native.pins(files), cpu=native.cpu()), f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    sys.setrecursionlimit(7900)
    run()
