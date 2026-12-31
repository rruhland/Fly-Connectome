"""CL2068. Repeat only the three disputed historical outcomes under responsive vision."""
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import rival_rise68_live as live
from .rival_rise68_live import branch, pins, ROOT, score, stride, transfer

SHIFTS = {"same": (0., 0.), "low": (-.001, 0.), "high": (.001, 0.),
          "under": (0., -.005), "over": (0., .005)}


def current(court, capture, cad, saved, base, point, j, change, check):
    a, res, env, _, _, _, _ = court
    camera, _, *limits = res
    k, sensor, ref, receipt = saved.restore(a)
    phase, candidate = change
    dz, bias = SHIFTS[phase]
    actor = deepcopy(base, {id(v): v for v in (base.models, base.practice, base.optical,
                                               base.ordinary.player.acquired)})
    actor.pending = candidate
    view = branch.GAME.View(actor, capture)
    actions = []
    for t in range(k, k+180):
        obs = branch.fork.observe(a, sensor, camera, t, ref, receipt)
        if t == k:
            assert obs == point["obs"][t]
            a.ball[2] += dz
        elif obs[1] is not None:
            obs[1][2] += bias
        action = np.r_[view.step(receipt, obs[1], a.joints.copy(), ref), 0.]
        actions.append(action.tolist())
        if t == k:
            assert not actor.pending and actor.branch in live.actor.HIGH
        ref, receipt, done = branch.fork.step(a, env, ref, limits, action)
        if receipt or done:
            break
    assert done or receipt
    one = a.point_placements()["delivered"][j]
    assert bool(one["near_landed"]) == bool(receipt)
    return dict(legal=bool(receipt), contact=one["near_contact"] is not None, paid=int(bool(receipt)),
                action=actions, ticks=len(actions), overlaps=[])


class Subset(live.Record):
    def __init__(self):
        super().__init__("stride")
        self.target = {k: r for k, r in self.target.items() if score.output(r, "stock")["grades"][0]["win"]
                       != score.output(r, "confirm")["grades"][0]["win"]}
        self.records = {tuple(r["index"]): r for r in score.read("live-stride.json.gz")["rows"]}

    def __call__(self, game, rows, files):
        for row in rows:
            key = tuple(row["index"])
            self.target.pop(key)
            data = {}
            for role in ("stock", "confirm"):
                same = row["results"][role+"_same"]
                assert same["action"] == self.records[key]["results"][role]["action"][:same["ticks"]]
                data[role] = {}
                for phase in SHIFTS:
                    y = row["results"][role+"_"+phase]
                    delta = next((i for i, (x, z) in enumerate(zip(same["action"], y["action"]))
                                  if x != z), None)
                    data[role][phase] = dict(win=y["legal"], hit=y["contact"], first_change=delta)
            self.rows.append(dict(index=key, results=data))


def run():
    sys.setrecursionlimit(8200)
    files = {Path(__file__), Path(live.__file__), *transfer.verify(), ROOT/"transfer.json.gz",
             ROOT/"live-stride.json.gz", ROOT/"SENSITIVITY.md"}
    store = Subset()
    schedule = {role+"_"+phase: (phase, role == "confirm")
                for phase in SHIFTS for role in ("stock", "confirm")}
    with ExitStack() as stack:
        who = live.intervention("stride", files, stack)
        stack.enter_context(patch.multiple(branch, Player=who, target_map=store.select, play=current))
        stack.enter_context(patch.object(branch.source, "ARCHIVE", stride.ROOT))
        branch.frame("carry", schedule, store, files)
    assert not store.target
    with (ROOT/"stress.json").open("x") as fp:
        json.dump(dict(rows=store.rows, cpu=process_time(), pins=pins(files)), fp, indent=2)
        fp.write("\n")


if __name__ == "__main__":
    run()
