"""CL2061. Offline forecast evaluation. No simulator objects enter the public estimator."""
import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import desk_law58 as law, flex_read61 as learner
from .desk_law58 import source, training, delivery, c
from .desk_authority57_score import judge

ROOT = Path("artifacts/cl2061_flex_read")
PLAN = ROOT/"PROTOCOL.md"
DATA = ROOT/"measurements.json.gz"
N = 8
L = len(learner.KNOTS)
PANEL = ("mjpg-same", "proxy-same", "proxy-early", "proxy-late")
TRANSFER = ("teacher", "swapped", "near", "far", "age")
SCORES = ("rigid", "frozen", "first", "online", "wrong", "age40", "known_age",
          "known_tool", "track_frozen", "track_online", "track_tool")
ROLES = ("frozen", "first", "online", "wrong", "age40", "known_age", "known_tool")


def source_set():
    optic = source.dev.cameras
    drops = source.fitted.drops
    return {PLAN, Path(__file__), Path(learner.__file__), Path(source.__file__),
            Path(training.__file__), Path(law.__file__), Path(judge.__file__), Path(c.__file__),
            c.CPP, c.CPP.with_name("fast_impact.cpp"), c.CPP.with_name("sliding_impact.inc"),
            Path(delivery.__file__), Path(delivery.fit.__file__), delivery.fit.FIT,
            Path(delivery.sim.__file__), Path(delivery.sim.replay.__file__),
            delivery.sim.replay.SOURCE, Path(optic.__file__), Path(optic.optics.__file__),
            Path(drops.__file__), drops.OLD, drops.CURVES, training.ROOT/"joint.json.gz",
            law.ROOT/"responses.json.gz", *[
               source.ROOT/f"{name}-{i}.json.gz" for name in PANEL for i in range(N)]}


def inputs():
    # Check historical library constants, independent of which tool was selected.
    old = source.fitted.drops.models()[0][:, 128:138].reshape(4, 2, 5)[:, :, :3]
    np.testing.assert_allclose(old, learner.TOOLS, rtol=0., atol=1e-15)
    arms = delivery.read(delivery.fit.FIT)["kernels"]
    rooms = {}
    for name in PANEL:
        by_room = [delivery.read(source.ROOT/f"{name}-{i}.json.gz") for i in range(N)]
        for r in by_room:
            assert r["mode"]+"-"+r["body"] == name
        rooms[name] = [[r["rows"][h["row"]] for h in r["histories"]["carry"]] for r in by_room]
    settings = [r["condition"] for r in by_room]
    joint = delivery.read(training.ROOT/"joint.json.gz")
    tapes = dict(zip(joint["active"], joint["commands"], strict=True))
    response = delivery.read(law.ROOT/"responses.json.gz")
    select = response["design"].index([1, 0, 0, 0, 0])
    witnesses = response["records"]["joint"]["factorial"]
    verification = {k: dict(zip(joint["active"], witnesses[s], strict=True))
                    for k, s in (("teacher", 0), ("swapped", select))}
    return arms, rooms, np.array(settings), tapes, verification


def playback(p, command, arm, end):
    world = delivery.sim.Court(p, arm)
    trace = world.advance(command[None, :end], dense=True)[0]
    q = np.vstack((world.start[0, c.Q], trace[:, -1, c.Q]))[:, 1:4]
    return world.start[0], trace, q


def prior_marks(row):
    log = row["log"][:row["end"]]
    marks = []
    for k, (t, q, ref, blade, frames, enabled, *_) in enumerate(log):
        assert abs(t - k/30.) < 1.e-8 and enabled == (k >= row["start"])
        for f in frames:
            assert f["stamp"] <= f["processed"] <= t + 1.e-8
            if f["face"] is not None:
                marks.append([f["stamp"], f["face"][1]])
    return marks, log[0][3][2]


def project(age, i, j, origin, trace):
    sensor = source.camera([age], i, j, "proxy")
    marks = []
    # Consume only through the final enabled observation.
    for block in [origin, *trace[:-1]]:
        for f in sensor.step(block):
            assert f.stamp <= f.processed <= np.atleast_2d(block)[-1, c.TIME] + 1.e-8
            if f.face is not None:
                marks.append([f.stamp, f.face[1]])
    return marks, sensor.blade[2]


def public_pitch(row, model_q):
    n = row["end"]
    q, ref = (np.asarray([x[k] for x in row["log"][:n]]) for k in (1, 2))
    shown = (q-q[0])[:, 1:4]/c.STEP
    np.testing.assert_allclose(np.rint(model_q[:-1]), shown, atol=1.e-9)
    u = np.asarray(row["command"])
    np.testing.assert_allclose((ref-ref[0])[1:]/c.STEP, u[:n-1], atol=1.e-9)
    return np.rint(shown)


def movement(row, name, settings, arms, tapes, verification):
    """Pair CL2049 calibration with each new movement. Truth stays on this side."""
    i, j, end = row["i"], row["j"], row["end"]
    key = i*N+j
    teacher = name in TRANSFER
    age, tool = int(settings[i, 0]), int(settings[i, 4])
    other = int(settings[(i+4) % N, 4])
    p = np.array(row["params"])
    partner = source.fitted.drops.models()[0][other, 128:138].reshape(2, 5)[:, :3]
    mix = dict(swapped=1., near=.25, far=.75).get(name, 0.)
    modes = p[128:138].reshape(2, 5)
    np.testing.assert_allclose(modes[:, :3], learner.TOOLS[tool], atol=1.e-15, rtol=0.)
    modes[:, :3] = (1.-mix)*modes[:, :3]+mix*partner
    # A label-informed mixture for diagnostics under interpolation. Its dynamics
    # need not equal a mixture of predictions from the basis tools.
    privileged = np.eye(4)[tool]*(1.-mix)+np.eye(4)[other]*mix
    if name == "age":
        age = 20 if age >= 45 else 70
    arm = arms["same" if teacher else name.split("-")[1]]
    u = np.asarray(row["command"])
    origin, trace, q = playback(p, u, arm, end)
    seen = public_pitch(row, q)
    if teacher:
        marks, radius = project(age, i, j, origin, trace)
        u = np.array(tapes[key])
        origin, trace, q = playback(p, u, arm, end)
    else:
        marks, radius = prior_marks(row)
    cost = learner.errors(seen, marks, radius)
    hit = c.contacts(trace)
    gap = judge.common_heights(trace, c)
    score = judge.streak(hit, gap, .045)
    if name in verification:
        proof = verification[name][key]
        assert proof["hits"] == hit.tolist() and proof["grades"][0] == score
    elif not teacher:
        np.testing.assert_array_equal(hit[:, [0, 2, 3]], np.array(
            [x for x in row["hits"] if x[3] <= end/30.+1.e-10]).reshape(-1, 7)[:, [0, 2, 3]])
        assert score == row["combined"]
    return dict(clock=age, label=privileged, cost=cost, marks=len(marks),
                end=end, start=row["start"], score=score, trace=trace,
                u=u[:end, 1:4], q=q, origin=origin, hits=hit, i=i, j=j)


def predict(move, online, first, wrong, nominal):
    """Generate complete forecasts before any selection of salient knots."""
    # The last two rows below are diagnostics. They cannot serve as public features.
    weights = np.array([np.full(4, .25), first.weights(), online.weights(), wrong.weights(),
                        online.weights(40), online.weights(move["clock"]), move["label"]])
    q = move["q"]
    raw = np.rint(q)
    speed = np.diff(q, axis=0) @ learner.VERTICAL * learner.RATE
    curves = []
    for k in range(move["start"], move["end"]):
        public = learner.forecast(raw[:k+1], move["u"][:k+1], nominal)
        diagnostic = learner.speeds(speed[:k+2]) if k+2 <= len(speed) else (
            learner.speeds(np.r_[speed, 0.]))
        curves.append(np.vstack([public[-1], weights @ public[:-1],
                                weights[[0, 2, 6]] @ diagnostic[:-1]]))
    assert len(SCORES) == curves[0].shape[0]
    return np.array(curves), weights


def summarize(move, online, first, wrong, nominal, reference):
    curves, weights = predict(move, online, first, wrong, nominal)
    a, b = move["start"], move["end"]
    delta = abs(curves[:, 3] - curves[:, 1]).max(axis=1)
    changed = np.flatnonzero(delta > 1.e-8)
    s = move["trace"].reshape(-1, 26)
    v = np.diff(s[:, 8], prepend=move["origin"][8])/np.diff(
        s[:, c.TIME], prepend=move["origin"][c.TIME])*1000.
    def value(flat, lead=1, *, actual=False):
        tick, knot = divmod(int(flat), L)
        k = tick-lead
        if not a <= k < b or tick >= b:
            return None
        p = curves[k-a, :, knot+lead*L]
        return [k, int(flat), float(s[flat, c.LIFT]*1000.) if actual else float(v[flat]),
                float(v[flat]), *p.tolist()]
    ids = np.flatnonzero(s[:, c.CLOSING] > 0.)
    assert len(ids) == len(move["hits"])
    middle, = np.flatnonzero(learner.KNOTS == .5)
    offers = [value(t*L+middle) for t in range(a+1, b)]
    active = dict(i=move["i"], j=move["j"], active=True, score=move["score"],
                  age=move["clock"], exposure=move["marks"], prior=online.samples,
                  accepted=move["cost"] is not None, delay=online.delays(), label=move["label"].tolist(),
                  weights=weights.tolist(), onset=int(changed[0]+a) if len(changed) else None,
                  far=[value(h, actual=True) for h in ids],
                  close=[value(h, 0, actual=True) for h in ids], windows=offers)
    if reference is not None:
        active["matched"] = [value(h) for h in reference]
    return active, ids


def evaluate(name, rooms, settings, arms, tapes, verification, reference):
    online = [learner.Evidence() for _ in range(N)]
    first = [learner.Evidence() for _ in range(N)]
    records, new = [], {}
    for j in range(N):
        pending = {}
        for i in range(N):
            row = rooms[i][j]
            assert (row["i"], row["j"]) == (i, j)
            if not row["active"]:
                records.append(dict(i=i, j=j, active=False))
                continue
            m = movement(row, name, settings, arms, tapes, verification)
            pending[i] = m["cost"]
            ref = reference.get((i, j))
            if ref is not None:
                np.testing.assert_array_equal(ref[1], m["q"])
                np.testing.assert_array_equal(ref[2], m["u"])
            r, ids = summarize(m, online[i], first[i], online[(i+4) % N], arms["same"],
                               ref[0] if ref else None)
            records.append(r)
            if name == "teacher":
                new[i, j] = ids, m["q"], m["u"]
        # Delay all learning by an offer, including for wrong-room controls.
        for i, cost in pending.items():
            if not first[i].samples:
                first[i].add(cost)
            online[i].add(cost)
    return records, new


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--record", action="store_true")
    record = args.parse_args().record
    t = process_time()
    pins = delivery.pins(source_set())
    arms, rooms, settings, tapes, verification = inputs()
    results, reference = {}, {}
    for name in (*PANEL, *TRANSFER):
        rows = rooms.get(name, rooms[PANEL[0]])
        results[name], new = evaluate(name, rows, settings, arms, tapes, verification, reference)
        reference.update(new)
        print(name, round(process_time()-t, 2), flush=True)
    result = dict(pins=pins, roles=list(ROLES), scores=list(SCORES), records=results)
    if record:
        delivery.store(DATA, result)
    else:
        assert result == delivery.read(DATA)
    print("Measurement verified" if not record else "Recorded", round(process_time()-t, 2))


if __name__ == "__main__":
    main()
