"""CL1811 offline diagnostic. Turn the blade edge-on and strike at mid-thickness."""
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import contact_rethink_search as teacher
from .contact_rethink_search import native, model, cpu, source

PLAN = model.ROOT / "SIDE.md"
LOCK = "947e26faa37b935b54a2493f2d27012d20c85ae2e9fcb40136c148e0792d763a"
SEARCH = "31db9c0b534245b44374db2c66863bd5318ab700868e8b8e1d9517bcd5f62ebe"
OUT = model.ROOT / "side.json.gz"


def wall(axis, rate, gap, incoming, outgoing, distance, sigma, velocity):
    # Instantaneous rotation contributes no normal speed at a radial point.
    normal = model.unit(outgoing-.9*incoming)
    desired = distance*normal
    speed = model.dot(normal, rate)
    bounce = .9*incoming+normal*(1.89*speed-1.79*model.dot(incoming, normal))
    err = np.column_stack(((gap-desired)/sigma, model.dot(axis, normal)/.032,
                           (bounce-outgoing)/velocity))
    return err, normal, desired, speed, bounce


def impact(kind, pose, ahead, ball, incoming, outgoing):
    assert kind == "wall"
    return wall(pose[:, 3:], 6000.*(ahead-pose)[:, :3], ball-pose[:, :3],
                incoming, outgoing, .096, .004, .37)


def residual(kind, a, pre):
    assert kind == "rim"  # Reuse the same slot and search driver as the first native comparison.
    pos = pre[:, :3]
    return wall(a[:, 7:10], pre[:, 12:15], pos-a[:, 4:7], pre[:, 3:6],
                teacher.target(pos), .093, .003, .23)[0]


def details(branch, result):
    tape = np.array(result["tape"])[None]
    records = []
    for k, win in zip(range(-20, 21), result["grid"], strict=True):
        d, pre = branch(tape, k*.00005)
        assert bool(d["legal"][0]) == win
        assert bool(d["approach"][0, 18] == 1) == result["grid_hits"][k+20]
        records.append(dict(pre=teacher.values(pre[0]), approach=teacher.values(d["approach"][0]),
                            exit=teacher.values(d["exit"][0]), landing=teacher.values(d["landing"][0])))
    return records


def start(d, tape, fit):
    # A single-slot container compatible with the paired search. No outcome as input to fit.
    return dict(tape=[None]*3+[tape.tolist()], lead=d["lead"], fit=dict(rim=fit))


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    from . import split_pace_native as cuts, first_states as states
    from . import late_meeting_drive as replay, braking_credit as job, early_reach
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from scripts.experimental import tt1065_rotary_transfer as body
    assert source.digest(PLAN) == LOCK and source.digest(teacher.OUT) == SEARCH
    files, zero, previous = native.inputs()
    search = source.read(teacher.OUT)
    assert all(source.digest(k) == v for k, v in search["pins"].items())
    files.update(map(Path, search["pins"]))
    files.update((PLAN, teacher.OUT, Path(__file__)))
    prior = {r["k"]: r for r in search["rows"]}
    survey = source.read(source.TEST)["rows"]
    arm, shift = body.Arm(), job.engine.load_shift()
    games = source.read(source.PRACTICE)["games"]
    bank = source.bank()
    fixed, _ = cuts.model.practice(bank, games)
    weights = model.motion.practice(games).weights()
    core, = os.sched_getaffinity(0)
    assert core == 3
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    limits = hand.limits[:, :5]
    env = long, sim, arena
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for k, b, a, cut in native.cases(files, hand, long, cuts, states, previous, survey):
                if k not in zero:
                    continue
                def branch(batch, dz):
                    moved = t.A.shifted(arena, cut, dz) if dz else cut
                    with patch.object(job.engine.native.advance, "LEAD", 40):
                        return job.engine.native.advance.extended(arena, sim, moved, False, batch)
                _, prefix, ref, last = native.old.movement(b, hand.limits, bank, fixed, cuts.model)
                with patch.object(model, "impact", impact):
                    tape, fit = model.solve("wall", np.array(b["f"]), ref, last, 72-b["lead"],
                                            limits, arm, shift, weights,
                                            early_reach.teach.seeds, early_reach.sink)
                full = np.vstack((prefix, tape))
                pilot = start(b, full, fit)
                grade, _ = branch(full[None], 0.)
                pilot.update(hits=[[None]*3+[bool(grade["approach"][0, 18] == 1)]],
                             wins=[[None]*3+[bool(grade["legal"][0])]])
                for key in ("approach", "exit", "landing"):
                    pilot[key] = [None]*3+[teacher.values(grade[key][0])]
                with patch.object(teacher, "residual", residual):
                    result = teacher.learn("rim", branch, pilot, limits)
                row = dict(k=k, id=b["id"], panel=b["panel"], leg=b["leg"], fit=fit,
                           pilot=full.tolist(), wall=result)
                if result["checks"]:
                    teacher.verify(t, env, cut, job, replay, result)
                    row["wall_grid"] = details(branch, result)
                if prior[k]["rim"]["checks"]:
                    row["rim_grid"] = details(branch, prior[k]["rim"])
                print(k, sum(sum(r["hit"]) for r in result["rounds"]),
                      sum(sum(r["win"]) for r in result["rounds"]), sum(result.get("grid", [])),
                      round(cpu(), 2), flush=True)
                rows.append(row)
    finally:
        arena.close()
        stock.close()
    assert {r["k"] for r in rows} == zero
    native.save(OUT, dict(rows=rows, pins=source.pins(files), cpu=cpu()))


if __name__ == "__main__":
    sys.setrecursionlimit(6500)
    main()
