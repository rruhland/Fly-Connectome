"""CL1554. First table movement after a bounce interruption, with paired actuator controls."""
from copy import deepcopy
from hashlib import sha256
import gzip
import json
from pathlib import Path

import numpy as np

from . import relative_inverse_score as prior
from .relative_inverse_score import motor, pitch, sim, source, third, PITCH, N, HOLD

ROOT = Path("artifacts/cl1554_first_return")
PROTOCOL = ROOT / "PROTOCOL.md"
PROBES = ROOT.parent / "cl486_live_revision/online/live-0.json.gz"
HISTORY = prior.ROOT / "results.json"
LOCK = {PROTOCOL:"64bd5769fbd794da0a894579ec4abc3b54b4c0157296e9cf7fd7fa5535c31282",
        HISTORY:"9665e8bb43e30af5ef8b9b0cd299f54ecb9b98c99e22aa6a666034a226cabb6e",
        PROBES:"44d04cd767306627bdddd584390040b334fae52d6263507823a4cc14d4c29d29"}


def switch(p):
    other = p.copy()
    other[31:40], other[40:49] = p[40:49], p[31:40]
    return other


def delay(tape):
    """One more exchange before application. Start at the neutral reference."""
    return np.vstack((np.zeros(5), tape[:-1]))


def train(state, p, tape, start):
    q = prior.rounded(sim.measured(p, tape))[start:]
    origin = tape[start-1, PITCH] if start else np.zeros(3)
    delta = np.diff(tape[start:, PITCH], axis=0, prepend=origin[None])
    taps = np.zeros((3, motor.TAPS))
    for v,d in zip(delta, np.diff(q, axis=0), strict=True):
        motor.advance(taps, v)
        state.learn(taps, d)


def recover(usual, rows, panels):
    p = prior.neutral(panels[0])
    table = motor.Dynamics(usual)
    for r in rows["initial"]:
        tape = np.zeros((N+HOLD, 5))
        tape[:N, PITCH] = r["commands"]
        tape[N:] = tape[N-1]
        train(table, p, tape, 0)
        assert table.updates == r["updates"]
    np.testing.assert_allclose(table.fit(), rows["before"], atol=1e-12, rtol=0)
    full, other = deepcopy(table), deepcopy(table)
    for j, (panel, r) in enumerate(zip(panels, rows["bounce"]["online"], strict=True)):
        assert r["seed"] == panel["seed"]
        start, stop = panel["start"], panel["stop"]
        tape = np.array(panel["commands"][0])
        tape[start:stop, PITCH] = r["commands"]
        tape[stop:, PITCH] = tape[stop-1, PITCH]
        a = np.array(panel["params"])
        train(full, a, tape, start)
        train(other, switch(a), tape, start)
        assert full.updates == other.updates == r["updates"]
        if j == 0:
            one = deepcopy(full)
    np.testing.assert_allclose(full.fit(), rows["after"], atol=1e-12, rtol=0)
    return p, dict(full=full, one=one, table=table, opposite=other, direct=table, feedback=table)


def target(arm, center, goal):
    # Express the small actual and target motion at the same archived crossing pose.
    origin = np.array(center) - np.deg2rad(goal[N//2])
    pair = arm.pose(origin + np.deg2rad(goal[7:9]))
    normal = pair[1, 3:] * np.sign(pair[1, 4])
    return dict(origin=origin, center=pair[1, :3], normal=normal,
                speed=30000. * (pair[1, :3] - pair[0, :3]) @ normal)


def probe(arm, desired, goal, usual, role, start, p, requests, lag):
    def plant(u):
        return sim.measured(p, delay(u) if lag else u)

    actor = motor.Movement(usual, deepcopy(start), np.zeros(3), prior.mode(role))
    tape = np.zeros_like(requests)
    actor.receive(np.zeros(3))
    for i in range(N):
        ref = requests[i, PITCH] - (requests[i-1, PITCH] if i else 0.)
        tape[i, PITCH] = actor.write(ref, 4)
        actor.receive(prior.rounded(plant(tape[:i+1]))[-1])
    tape[N:] = tape[N-1]
    if role == "direct":
        np.testing.assert_array_equal(requests, tape)
    assert abs(tape).max() <= 34
    velocity = np.diff(tape[:N], axis=0, prepend=np.zeros((1, 5)))
    assert abs(velocity).max() <= 8
    assert abs(np.diff(velocity, axis=0, prepend=np.zeros((1, 5)))).max() <= 4
    q = plant(tape)
    pair = arm.pose(desired["origin"] + np.deg2rad(q[7:9]))
    n = desired["normal"]
    speed = 30000. * (pair[1, :3]-pair[0, :3]) @ n
    face = pair[1, 3:] * np.sign(pair[1, 4])
    angle = np.arcsin(np.clip([face[2], n[2]], -1., 1.))
    err = abs(q[1:N+1, PITCH]-goal[1:N+1, PITCH]) / pitch.STEP
    stats = {}
    for tag, a in (("measured", q[:N+1]), ("issued", np.vstack((np.zeros(5), tape[:N]))*pitch.STEP)):
        motion = sim.motion.score(np.arange(N+1)/30, a, sim.motion.AXES)["arm"]
        stats[tag] = {k:motion[k] for k in ("speed", "jerk_per_speed", "reversals")}
    return dict(commands=tape[:N, PITCH].astype(int).tolist(), actual=float(speed),
                error=float(abs(speed-desired["speed"])), mae=float(err.mean()), early=float(err[:5].mean()),
                center=float(1000*np.linalg.norm(pair[1, :3]-desired["center"])),
                loft=float(np.rad2deg(abs(angle[0]-angle[1]))), motion=stats,
                travel=float(np.linalg.norm(np.diff(q[N:], axis=0), axis=1).sum()))


def stats(rows, role):
    a, b = [r["arms"][role] for r in rows], [r["arms"]["full"] for r in rows]
    errors = np.array([r["error"] for r in a])
    full = np.array([r["error"] for r in b])
    changed = []
    for x, y in zip(a, b, strict=True):
        idx = np.flatnonzero(np.any(np.array(x["commands"]) != y["commands"], axis=1))
        if len(idx):
            changed.append(int(idx[0]))
    diff = (errors-full).reshape(4, -1).mean(1)
    eligible = [(r, s) for r, s in zip(rows, a, strict=True) if abs(r["target"]) > 10.]
    wrong = sum(s["actual"]*r["target"] <= 0 for r,s in eligible)
    motion = {tag:{k:float(np.mean([s["motion"][tag][k] for s in a]))
                   for k in ("speed", "jerk_per_speed", "reversals")} for tag in ("issued", "measured")}
    return dict(mae=float(errors.mean()), by_history=errors.reshape(4,-1).mean(1).tolist(),
                omit_best=float((diff.sum()-max(diff))/3), n=len(rows),
                passed=int(sum(errors <= 10)), changed=len(changed), first=changed.count(0),
                before_anchor=sum(i < 8 for i in changed), eligible=len(eligible), wrong=wrong,
                saved=int(sum((errors > 10) & (full <= 10))), displaced=int(sum((errors <= 10) & (full > 10))),
                motion=motion, **{k:float(np.mean([s[k] for s in a]))
                                 for k in ("loft", "center", "early", "travel")
                                 }, counts=float(np.mean([s["mae"] for s in a])))


def main(output=ROOT/"results.json"):
    from scripts.experimental import tt1065_rotary_transfer as body
    for file, key in LOCK.items():
        assert sha256(file.read_bytes()).hexdigest() == key
    data = json.loads(HISTORY.read_text())
    for filename, key in data["pins"].items():
        assert sha256(Path(filename).read_bytes()).hexdigest() == key
    files = [*LOCK, Path(__file__), Path("tests/test_first_return_speed.py"), body.MODEL, Path(body.__file__)]
    arm = body.Arm()
    usual = np.array(data["usual"])
    panels = json.loads(third.PREFIX.read_text())["rows"]
    donor = [prior.neutral(r) for r in json.loads(source.PREFIX.read_text())["panels"]["CL1502"]["rows"]
             if r["offer"] == 0]
    games = json.loads(gzip.decompress(PROBES.read_bytes()))["games"]
    approaches, _ = prior.requests(PROBES)
    probes = []
    for game, items in zip(games, approaches, strict=True):
        name, launch, u = items[0]
        assert "/point0/" in name
        center = game["points"][0]["obs"][int(name.split("tick")[1])][2]
        goal = np.mean([sim.measured(p, u) for p in donor], axis=0)
        probes.append((name, launch, u, goal, target(arm, center, goal)))
    ids = {t[1] for t in probes}
    assert len(ids) == len(probes) == 24
    for path in (prior.TEST, prior.DONOR):
        other = json.loads(gzip.decompress(path.read_bytes()))["games"]
        assert not ids & {x["card"]["id"] for g in other for x in g["points"]}
    out = {key:[] for key in ("same", "delayed", "swapped")}
    for i, group in enumerate(data["rows"]):
        p, memories = recover(usual, group, [r for r in panels if r["group"] == i])
        for condition, rows in out.items():
            machine = switch(p) if condition == "swapped" else p
            for name, launch, tape, goal, desired in probes:
                arms = {role:probe(arm, desired, goal, usual, role, m, machine, tape, condition == "delayed")
                        for role, m in memories.items()}
                rows.append(dict(history=i, name=name, launch=launch, target=float(desired["speed"]), arms=arms))
        print(i, sim.cpu_time(), flush=True)
    summary = {k:{r:stats(rows, r) for r in memories} for k,rows in out.items()}
    passed = all(s["full"]["mae"] <= .9*s[r]["mae"] and s[r]["omit_best"] > 0 and
                 s["full"]["wrong"] <= s[r]["wrong"]
                 for s in (summary["same"], summary["delayed"]) for r in ("table", "opposite", "feedback"))
    result = dict(summary=summary, passed=passed, rows=out, pins=source.pins(files), cpu=sim.cpu_time())
    with output.open("x") as stream:
        json.dump(result, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
    print("Advance", passed, result["cpu"])


if __name__ == "__main__":
    main()
