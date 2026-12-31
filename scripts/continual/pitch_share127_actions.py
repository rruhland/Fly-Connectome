"""How much of the unbounded correction survives as a change in action? Scoring only."""
from copy import copy
import gzip
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from .pitch_share127_score import panel, active, sim, ROOT, motor, prior, fit

# CL2062 stationary finite-difference geometry. mm per degree, nominal counts.
GRADIENT = np.array([-4.935509953355506, -5.402940663393266, -4.153562072358399])*360./4096.
ROLES = ("lift", "share", "frozen", "prior")


class Local(motor.Actor):
    """Copy the pre-read internal state before each local control comparison."""
    def __init__(self, *args):
        super().__init__(*args)
        self.actions = []

    def _infer(self, ref, q, dq, cue):
        def difference(other, role):
            other.load = copy(self.load)
            if role == "frozen":
                other.load.mode = "frozen"
                other.load.evidence = motor.Evidence()
            else:
                other.load.w = tuple(map(float, panel.learned()[role]))
            proposal = motor.Actor._infer(other, ref, q, dq, cue)
            return [int(round(r/sim.TICK)) for r in proposal[1:4]]
        choices = [difference(copy(self), k) for k in ROLES]
        action = super()._infer(ref, q, dq, cue)
        self.actions.append([[int(round(r/sim.TICK)) for r in action[1:4]], *choices])
        return action


def condition(mode, files):
    accumulated = []
    model = prior.settings()
    limits = {role:[] for role in ("carry", "prior", "fixed", "common")}
    for i in range(panel.ROOMS[mode]):
        path = panel.path(mode, i)
        files.add(path)
        blob = json.load(gzip.open(path))
        assert panel.pins() == blob["pins"]
        cursor = panel.Session()
        for item in blob["trials"]:
            for role in limits:
                trial = item["paths"][item["roles"][role]["index"]]["record"]
                if trial and trial["active"] is not None:
                    line = [x for x in trial["exchanges"] if x["wrote"] or x.get("retained")]
                    limits[role].extend(active.base.counts(x["issued"], line[0]["ref"])[1:4] for x in line)
            row = item["paths"][item["roles"]["carry"]["index"]]
            if not row["record"]:
                continue
            model_now = cursor.issue("carry", model)
            actor = Local(model_now, cursor.curve)
            with patch.object(active, "Actor", lambda m, c: actor):
                replay = active.replay(row["record"], model_now, cursor.curve)
            sim.verify(replay)
            assert sum(p.enabled for p in replay.proposals) == len(actor.actions)
            accumulated.extend(actor.actions)
            cursor = cursor.next("carry", row, replay.memory)
    u = np.array(accumulated)
    result = {}
    for k, role in enumerate(ROLES):
        d = u[:, 0]-u[:, k+1]
        moved = np.any(d, axis=1)
        step = d.sum(axis=1)
        both = moved & (step == 0)
        result[role] = dict(changes=int(moved.sum()), changed_axes=(d != 0).sum(axis=0).tolist(),
                    pitch_preserved=int(both.sum()), shoulder_eased=int(np.sum(abs(u[:, 0, 0]) <
                                      abs(u[:, k+1, 0]))), shoulder_increased=int(np.sum(abs(u[:, 0, 0]) >
                                      abs(u[:, k+1, 0]))), absolute_height_mm=float(abs(d@GRADIENT).sum()),
                    average_pitch_change=abs(step).mean(), average_height_mm=abs(d@GRADIENT).mean())
    stops = {k: dict(n=len(v), at_limit=(abs(np.array(v)) == 34).sum(axis=0).tolist())
             for k, v in limits.items()}
    return dict(reads=len(u), compared=result, limits=stops)


def main():
    start = process_time()
    files = {Path(__file__), Path(panel.__file__), Path(__file__).with_name("opening_replay.py")}
    data = {k: condition(k, files) for k in ("desk", "delayed", "fresh")}
    fit.src.write(ROOT/"actions.json", dict(results=data, files=fit.src.pin(files), cpu=process_time()-start))


if __name__ == "__main__":
    main()
