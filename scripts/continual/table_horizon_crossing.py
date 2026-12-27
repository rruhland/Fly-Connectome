"""CL1802. Causal projected crossing with a fixed, previously tested alternative."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from . import table_horizon as model, table_horizon_direct_score as direct
from .table_horizon_direct_score import source, cpu, ROOT, score, update

PLAN = ROOT / "CROSSING.md"
LOCK = "a809a41fea8fbfb80436129635217d5f51838c4e61ca2a6f02bec5768491f885"
INPUT = ROOT / "direct.json.gz"
HASH = "53ac1df89f782a167dc7914f33e8b990f6dbcbfa1a3103203823e57937218eb4"
OUT = ROOT / "crossing.json"
ROLES = ("carry", "freeze", "reset", "rotate", "blind", "static")


def gap(ball, pose, shift):
    normal = pose[:, 3:]*np.sign(pose[:, 4:5])
    delta = ball - pose[:, :3] - shift
    depth = np.sum(normal*delta, axis=1)
    tangent = delta - depth[:, None]*normal
    crossing = np.flatnonzero((depth[:-1] >= .026) & (depth[1:] < .026))
    if not len(crossing):
        return None
    i = crossing[0]
    fraction = (depth[i] - .026)/(depth[i] - depth[i+1])
    point = tangent[i] + fraction*(tangent[i+1] - tangent[i])
    return float(np.linalg.norm(point))


def predict(f, lead, origin, tape, limits, coef, arm, shift):
    references = model.references(origin, tape, limits)
    measured = model.prediction(references, coef)
    clock = 60.*f[2]
    offsets = np.arange(-12., 7.)
    times = lead + clock + offsets
    if times[0] < model.TAPS or times[-1]+1 >= len(measured):
        return None
    at = np.vstack([model.interpolate(measured, t)[0] for t in times])
    aim = np.zeros((len(times), 12))
    aim[:, 10] = offsets/6.
    ball = model.flight.target(f, aim)[0]
    return gap(ball, arm.pose(at), shift)


def replay(data, old, practice, pace, body):
    with np.load(direct.SHIFT) as f:
        shift = f["shift"]
    arm, bank = body.Arm(), source.bank()
    fixed, ids = pace.practice(bank, practice)
    initial = model.practice(practice)
    memories = {role: deepcopy(initial) for role in ("carry", "reset", "rotate")}
    limits = np.asarray(data["limits"])
    rows = []
    for b, r in zip(old, data["rows"], strict=True):
        assert b["id"] not in ids and r["id"] == b["id"] and b["leg"] == r["leg"]
        if r["leg"] == 1:
            memories["reset"] = deepcopy(initial)
        origin, f = np.asarray(b["ref"]), np.asarray(b["f"])
        info = pace.target.inputs(bank, arm, shift, f, origin, limits)
        radius = float(np.linalg.norm(info[-1][0]))
        assert radius == r["radius"]
        distances = dict.fromkeys(ROLES)
        if radius > .055:
            rate = pace.intent(fixed, np.asarray(b["x"]), "full")
            before, current, last = pace.pace.begin(rate, b["lead"], origin, limits)
            planned = pace.pace.finish(info[0], 60*f[2], origin, current, last, limits)
            tape = np.vstack((before, planned))
            n = b["lead"] + 4
            np.testing.assert_array_equal(tape[:n], b["rates"][2][:n])
            np.testing.assert_array_equal(before, r["rates"][-1][:b["lead"]])
            for role in ROLES[:-1]:
                coef = memories.get(role, initial).weights()
                if role == "rotate":
                    coef = np.roll(coef, 2, axis=0)
                if role == "blind":
                    coef.fill(0.)
                distances[role] = predict(f, b["lead"], origin, tape, limits, coef, arm, shift)
            distances["static"] = radius
        chosen = {role: value is not None and value > .096 for role, value in distances.items()}
        rows.append(dict(k=r["k"], id=r["id"], leg=r["leg"], distances=distances, chosen=chosen))
        for role, mem in memories.items():
            source_row, i = (r, -1) if chosen[role] else (b, 2)
            update(mem, origin, source_row["rates"][i], source_row["q"][i], source_row["steps"][i], limits)
    return rows


def main():
    from . import split_pace as pace
    from scripts.experimental import tt1065_rotary_transfer as body

    assert source.digest(PLAN) == LOCK and source.digest(INPUT) == HASH
    data = source.read(INPUT)
    assert all(source.digest(k) == v for k, v in data["pins"].items())
    old = source.read(source.TEST)["rows"]
    rows = replay(data, old, source.read(source.PRACTICE)["games"], pace, body)
    histories = direct.paths(data["rows"], old)
    paths = {role: histories[role] for role in ("wait", "early", "legacy")}
    for role in ROLES:
        paths[role] = {r["k"]: paths["legacy" if r["chosen"][role] else "early"][r["k"]] for r in rows}
    flagged = [r["k"] for r in rows if r["distances"]["static"] is not None]
    groups = dict(all=list(range(len(rows))))
    for panel in (914, 1102):
        groups[str(panel)] = [i for i in groups["all"] if old[i]["panel"] == panel]
        groups[f"first6_{panel}"] = [i for i in groups[str(panel)] if old[i]["game"] < 6]
    panels = {name: direct.summarize(paths, keys) for name, keys in groups.items()}
    for role in ROLES:
        selected = [k for k in flagged if rows[k]["chosen"][role]]
        summary = panels["all"][role]
        summary["flags"] = dict(n=len(selected), valid=sum(rows[i]["distances"][role] is not None for i in flagged),
                                misses=sum(not paths["early"][i]["touch"] for i in selected),
                                wins=sum(paths["early"][i]["wins"][0] for i in selected),
                                different=sum(rows[i]["chosen"][role] != rows[i]["chosen"]["carry"] for i in flagged))
        print(role, summary["flags"], summary["legal"], summary["stable"], summary["vs_early"]["nominal"])
    grid = [k for k in flagged if not paths["early"][k]["touch"] and all(paths["carry"][k]["wins"])]
    files = {INPUT, PLAN, Path(__file__), Path(direct.__file__), Path(score.__file__), Path(model.__file__),
             Path(source.__file__), source.TEST, source.PRACTICE, *source.TRAIN, direct.SHIFT, body.MODEL}
    result = dict(rows=rows, panels=panels, motion=direct.movement(paths, flagged),
                  grid=grid, pins=source.pins(files), cpu=cpu())
    with OUT.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("grid", grid, "cpu", cpu())


if __name__ == "__main__":
    main()
