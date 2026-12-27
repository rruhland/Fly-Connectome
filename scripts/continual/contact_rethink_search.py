"""CL1811. Offline privileged local teaching from true incoming and blade measurements."""
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import contact_rethink_native as native
from .contact_rethink_native import model, cpu, source

PLAN = model.ROOT / "NATIVE.md"
LOCK = "7a0cc11d2f8efa9ef360b6a49e8a8f641a85758ae78041590d4d4c7a72741d27"
PILOT = "2cad354b52e45f63c2d62a9780c57189c9075be8f9e2d24603bc73d190cdefcb"
OUT = model.ROOT / "search.json.gz"
SCALES = (.72, .55, .36, .20, .11, .06, .035, .018)
AXES = np.vstack((np.zeros(10), np.eye(10), -np.eye(10)))
ROLES = model.ROLES[2:]


def tapes(base, x, lead, time, limits):
    step = limits[0, :5]
    k = np.arange(len(base)-lead+1)
    start = model.motion.flight.ramp(k, 3.)
    drive = model.motion.flight.ramp(k-time+6., 4.)
    release = model.motion.flight.ramp(k-time-1., 4.)
    early = np.diff(start-drive)/(time-5.5)
    late = np.diff(drive-release)-4.*early
    u = base[lead:]+(.110*early[:, None]*x[:, None, :5]+.021*late[:, None]*x[:, None, 5:])/step
    return np.concatenate((np.broadcast_to(base[:lead], (len(x), lead, 5)), np.clip(u, -.8, .8)), axis=1)


def target(ball):
    t = .655
    h = -np.expm1(-.54*t)/.54
    return (np.array([0., .62, .78 + 9.81*(t-h)/.54])-ball)/h


def residual(role, a, pre):
    """Actual body error at first touch or closest approach, strictly offline."""
    pos, incoming, angular, center = (pre[:, i:i+3] for i in (0, 3, 9, 12))
    gap = pos-a[:, 4:7]
    face = a[:, 7:10]
    destination = target(pos)
    impulse = destination-.9*incoming
    if role == "rim":
        normal = model.unit(impulse)
        point = model.support(normal, face)
        offset = gap-point-.017*normal
        space = offset/.003
    elif role == "face":
        normal = np.where(face[:, 1:2] > 0., 1., -1.)*face
        depth = model.dot(gap, normal)
        transverse = gap-depth*normal
        point = transverse+.006*normal
        space = np.column_stack(((depth-.023)/.004, transverse/.035))
    else:
        raise ValueError(role)
    speed = model.dot(normal, center+np.cross(angular, point))
    velocity = .9*incoming + normal*(1.89*speed - 1.79*model.dot(normal, incoming))
    return np.column_stack((space, (velocity-destination)/.23))


def choose(x, err, hit, win, exit_velocity, landing, scale):
    valid = np.isfinite(err).all(1)
    score = np.linalg.norm(err, axis=1) + .09*np.linalg.norm(x, axis=1)
    score = np.where(valid, score+np.where(hit, 0., 2.), 1.e5)
    scores = np.where(win, -1.e3+np.linalg.norm(landing[:, :2]-[0., .65], axis=1), score)
    best = int(scores.argmin())
    if not valid[best]:
        return x[0].copy(), scores
    dx = x[valid]-x[best]
    dy = err[valid]-err[best]
    effect = np.linalg.solve(dx.T@dx+.035*scale**2*np.eye(10), dx.T@dy)
    step = np.linalg.solve(effect@effect.T + .42*np.eye(10), -effect@err[best])
    if win[best]:
        # Continue near a legal solution for stability tests.
        step = .1*step
    center = x[best]+step/max(1., np.linalg.norm(step)/1.45)
    return np.clip(center, -3., 3.), scores


def values(a):
    return np.where(np.isfinite(a), a.astype(object), None).tolist()


def learn(role, branch, pilot, limits):
    j = model.ROLES.index(role)
    base = np.asarray(pilot["tape"][j])
    lead, time = pilot["lead"], pilot["fit"][role]["time"]
    center = np.zeros(10)
    rows = []
    candidates = {}
    ordered = []
    for i, scale in enumerate(SCALES):
        x = center+scale*AXES
        batch = tapes(base, x, lead, time, limits)
        if i == 0:
            np.testing.assert_array_equal(batch[0], base)
        assert (batch[:, :lead] == base[:lead]).all() and np.max(abs(batch)) <= .8
        d, pre = branch(batch, 0.)
        hit = d["approach"][:, 18] == 1
        win = d["legal"].astype(bool)
        if i == 0:
            assert bool(hit[0]) == pilot["hits"][0][j] and bool(win[0]) == pilot["wins"][0][j]
            for key in ("approach", "exit", "landing"):
                np.testing.assert_array_equal(d[key][0], np.array(pilot[key][j], float))
        err = residual(role, d["approach"], pre)
        center, rank = choose(x, err, hit, win, d["exit"][:, 2:5], d["landing"], scale)
        rows.append(dict(x=x.tolist(), win=win.tolist(), hit=hit.tolist(),
                         approach=values(d["approach"]), pre=values(pre), exit=values(d["exit"]),
                         landing=values(d["landing"]), rank=values(rank)))
        for b, u in enumerate(batch):
            sig = u.tobytes()
            if sig in candidates:
                continue
            candidates[sig] = (i, b)
            if win[b]:
                ordered.append((rank[b], i, b, u))
    ordered = sorted(ordered, key=lambda v: v[:3])[:16]
    report = dict(unique=len(candidates), rounds=rows, checks=[])
    if ordered:
        finalists = np.stack([u for _, _, _, u in ordered])
        grades = [branch(finalists, dz)[0]["legal"].astype(bool) for dz in (-.001, .001)]
        passed = [bool(v) for v in grades[0] & grades[1]]
        checks = [dict(index=[i, b], wins=[bool(g[n]) for g in grades])
                  for n, (_, i, b, _) in enumerate(ordered)]
        idx = passed.index(True) if any(passed) else 0
        report.update(checks=checks, choice=idx, tape=finalists[idx].tolist())
    return report


def verify(t, env, cut, job, replay, result):
    idx = result["choice"]
    check = result["checks"][idx]
    ri, b = check["index"]
    batch = np.asarray(result["tape"])[None]
    wins, hits = [], []
    for k in range(-20, 21):
        start = t.A.shifted(env[2], cut, .00005*k) if k else cut
        out, q, steps = replay.proof(job, env, start, batch)
        wins.append(bool(out["legal"][0]))
        hits.append(bool(out["approach"][0, 18] == 1))
        if k == 0:
            for field in ("approach", "exit", "landing"):
                np.testing.assert_array_equal(out[field][0], np.array(result["rounds"][ri][field][b], float))
            result["q"] = q[0, :steps[0]].tolist()
    assert wins[20] and [wins[0], wins[40]] == check["wins"]
    result.update(grid=wins, grid_hits=hits)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    from . import split_pace_native as cuts, first_states as states
    from . import late_meeting_drive as replay, braking_credit as job
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    assert source.digest(PLAN) == LOCK and source.digest(model.OUT) == PILOT
    files, zero, previous = native.inputs()
    data = source.read(model.OUT)
    files.update((PLAN, model.OUT, Path(__file__), Path(native.__file__)))
    assert all(source.digest(k) == v for k, v in data["pins"].items())
    files.update(map(Path, data["pins"]))
    pilots = {r["k"]: r for r in data["rows"]}
    survey = source.read(source.TEST)["rows"]
    core, = os.sched_getaffinity(0)
    assert core == 3
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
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
                row = dict(k=k, id=b["id"], panel=b["panel"], leg=b["leg"])
                for role in ROLES:
                    result = learn(role, branch, pilots[k], hand.limits[:, :5])
                    if result["checks"]:
                        verify(t, env, cut, job, replay, result)
                    row[role] = result
                    print(k, role, sum(sum(r["hit"]) for r in result["rounds"]),
                          sum(sum(r["win"]) for r in result["rounds"]), sum(result.get("grid", [])),
                          round(cpu(), 2), flush=True)
                rows.append(row)
    finally:
        arena.close()
        stock.close()
    assert {r["k"] for r in rows} == zero
    native.save(OUT, dict(rows=rows, pins=source.pins(files), roles=ROLES, cpu=cpu()))


if __name__ == "__main__":
    sys.setrecursionlimit(6500)
    main()
