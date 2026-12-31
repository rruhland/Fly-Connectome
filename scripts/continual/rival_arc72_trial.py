"""CL2072. Grade committed actions on identical original and perturbed arrivals."""
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import rival_arc72 as motor, rival_rise68_trial as replay
from .rival_rise68_trial import pins, archive, high, match, shadow, games, SOURCE

ROOT = Path("artifacts/cl2072_rival_arc")
PLAN = ROOT/"PROTOCOL.md"
DEV = dict(earlier=(SOURCE["earlier"], "earlier"), next=(SOURCE["next"], "next"),
           carry=(SOURCE["carry"], "carry"), stride=(ROOT.parent/"cl2063_rival_stride", "carry"))
EXTRA = dict(release_a=(ROOT.parent/"cl2042_rival_release", "earlier"),
             release_b=(ROOT.parent/"cl2042_rival_release", "next"),
             settle=(ROOT.parent/"cl1993_rival_confirm", "settle"),
             high=(ROOT.parent/"cl1993_rival_confirm", "high"))
SHIFTS = ("nominal", "low", "high", "left", "right", "late", "early")
SHA = Path("artifacts/cl159_signed_gap/observations.npz")


def movement(files):
    """Use only high approaches selected by the public controller in CL1979 joint."""
    from scripts.experimental import tt1065_rotary_transfer as body
    files.update({body.MODEL, Path(body.__file__), SHA, Path(games.__code__.co_filename)})
    memory = motor.TRACK.Tracking()
    for game in games(SOURCE["joint"], "joint", files):
        for p, _, j, r, offset, cue, _ in match.witness.windows(game):
            if not j or cue.get("branch") not in motor.prior.HIGH:
                continue
            t = r["tick"]-offset
            n = min(46, round(r["choice"]["f"][2]*60))
            block = p["obs"][t+4:t+n+1]
            memory.observe(*(np.array([o[k][:5] for o in block]) for k in (2, 3)))
    with np.load(SHA) as data:
        return (body.Arm(), data["shift"], memory.weights()), memory.n


def perturb(court, state, batch, name):
    """Offline, independent grade. Do not reveal any shift or state to a controller."""
    a = court.native
    cut = court.body.restore(state, a, court.hand, court.long)
    if name != "nominal":
        cut.restore(a)
        if name in ("late", "early"):
            t = .002 if name == "early" else -.002
            acceleration = np.array([0., 0., -9.81])-.13*np.linalg.norm(a.velocity)*a.velocity
            a.ball[:] += (a.velocity+.5*t*acceleration)*t
            a.velocity[:] += acceleration*t
        elif name in ("left", "right"):
            a.ball[0] += .005 if name == "right" else -.005
        elif name in ("low", "high"):
            a.ball[2] += .001 if name == "high" else -.001
        else:
            raise ValueError(name)
        cut = type(cut).capture(a, cut.args)
    engine = court.job.fork.engine.native.advance
    with patch.object(engine, "LEAD", 14):
        grade, _ = engine.extended(a, court.env[1], cut, bool(state["latch"]), batch)
    return np.stack([grade["approach"][:, 18] > 0, grade["legal"] > 0], axis=1)


def fingerprint(p, event):
    """Label repeated incoming physical flights outside the actor."""
    contact = event["far_contact"]
    e = next(x for x in p["events"] if x["time"] > contact["time"] and x["kind"] == "separation"
             and x.get("collider") == "rival_racket")
    value = np.r_[np.round(e["ball"], 3), np.round(e["velocity"], 2), np.round(e["spin"], 1)]
    return sha256((value+0.).astype("<f8").tobytes()).hexdigest()


def trials(court, case, params, models):
    (_, _, state), p, t, m, _ = case
    a = replay.prepare(params, court.limits, p, t, m)
    n = match.check_start(p, m, t)
    packets = [o[1] for o in p["obs"][t:t+46]]
    drive = motor.Drive(a, models)
    issued = np.array([drive.issue(packets[k] if k < len(packets) else None) for k in range(46)])
    offers = {key: motor.revise(motor.held(a), court.limits[0], drive.updated, drive.meet, key)
              for key in motor.ROLES[1:]}
    np.testing.assert_array_equal(issued, offers["both"])
    if drive.meet is not None:
        assert drive.updated < n
    tasks = dict(stock=replay.Replay(motor.prior.Drive(deepcopy(a), "stock"), packets))
    mapping, representatives = dict(stock="stock"), {}
    for key, u in offers.items():
        mapping[key] = representatives.setdefault(u.tobytes(), key)
        if mapping[key] == key:
            tasks[key] = match.env.fixed(u)
    results = court.run(state, tasks, heights=(0.,))
    original = results["stock"]
    steps = min(n, len(original["q"]))
    np.testing.assert_allclose(original["tape"][:steps], np.asarray(p["actions"][t:t+steps])[:, :5],
                               rtol=0., atol=1.e-8)
    np.testing.assert_allclose(original["q"][:steps], [o[2] for o in p["obs"][t:t+steps]],
                               rtol=0., atol=1.e-7)
    previous = p["placements"]["delivered"][m["j"]]
    assert original["grades"][0]["win"] == previous["near_landed"]
    assert original["grades"][0]["hit"] == bool(previous["near_contact"])
    tapes = np.array([row["tape"] for row in results.values()])
    grades = np.stack([perturb(court, state, tapes, name) for name in SHIFTS], axis=1)
    focus = {mapping[k]: results[mapping[k]] for k in ("stock", "hold", "both")}
    shadow.measure(court, state, focus, n)
    for (label, row), grade in zip(results.items(), grades, strict=True):
        assert grade[0].tolist() == [row["grades"][0][k] for k in ("hit", "win")]
        row["checks"] = grade.tolist()
        if label not in focus:
            row.pop("q")
            row.pop("tape")
    est = None
    if drive.meet is not None:
        meet, tangent, _, _, net, leverage = drive.meet
        est = dict(t=meet, r=float(np.linalg.norm(tangent)), net=net,
                   lift=leverage, change=motor.request(drive.meet, "both").tolist())
    return dict(index=[m["i"], m["p"], m["j"]], n=n, branch=a.branch,
                flight=fingerprint(p, previous), at=drive.updated, estimate=est,
                roles=mapping, results=results)


def run(stage):
    group = {"development": DEV, "additional": EXTRA}[stage]
    dest = ROOT/f"{stage}.json.gz"
    assert not dest.exists()
    files = {Path(__file__), PLAN, Path(pins.__code__.co_filename),
             *[Path(x.__file__) for x in (motor, motor.prior, motor.optical, motor.TRACK,
                motor.TRACK.flight, replay, archive, high, high.motion, high.prior, match,
                match.witness, shadow, motor.prior.camera)],
             Path(motor.prior.renewed.__code__.co_filename)}
    if stage == "additional":
        files.add(ROOT/"development.json.gz")
        with gzip.open(ROOT/"development.json.gz") as fp:
            data = json.load(fp)
        assert pins(data["pins"]) == data["pins"]
    params = high.load(files)
    models, records = movement(files)
    panel = {}
    with match.native(files) as court:
        files.add(Path(court.job.fork.engine.native.advance.__file__))
        for name, (folder, role) in group.items():
            rows = []
            for case in archive.cases(match, folder, role, files):
                if (case[3]["trial"] or {}).get("branch") not in motor.prior.HIGH:
                    continue
                r = trials(court, case, params, models)
                rows.append(r)
                print(name, r["index"], " ".join("".join("+" if win else "-" for hit, win
                      in r["results"][key]["checks"]) for key in r["roles"].values()),
                      round(process_time(), 1), flush=True)
            panel[name] = rows
    data = dict(panels=panel, tracked=records, weights=models[2].tolist(),
                grades=list(SHIFTS), cpu=process_time(), pins=pins(files))
    with dest.open("xb") as fp:
        fp.write(gzip.compress(json.dumps(data, separators=(",", ":"), allow_nan=False).encode(), mtime=0))
    print("complete", stage, data["cpu"], flush=True)


if __name__ == "__main__":
    sys.setrecursionlimit(8200)
    run(sys.argv[1])
