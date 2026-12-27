"""CL1657. Chronological comparison on recorded public arm trajectories."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import hold_forecast as logs, peer_motion, response_shape, servo_profile
from .peer_motion import Observer, PHASES, ROLES, STEP, phase

ROOT = Path("artifacts/cl1657_peer_motion")
DIST = ROOT.parent / "cl1406_servo_distribution/results.json"
SHAPE = ROOT.parent / "cl1271_response_shape/results.json"
SIM = ROOT.parent / "cl1652_gap_transfer"
LOCK = "fa4234773faa134c1117ea86d1f4f85186e2266bc28932905ca0053a0d170f89"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def average_precision(events, estimates):
    """Treat a set of identical risks as one threshold."""
    if not any(events):
        return None
    order = np.argsort(-estimates)
    end = np.r_[np.diff(estimates[order]) != 0, True]
    h = np.cumsum(events[order])[end]
    n = np.arange(1, len(events)+1)[end]
    return np.dot(np.diff(h, prepend=0), h/n) / h[-1]


def score(rows):
    if not rows:
        return dict(n=0)
    event = np.array([r["event"] for r in rows])
    base = np.array([r["risk"]["base"] >= .5 for r in rows])
    models = {}
    for role in ("base", *ROLES):
        risk = np.array([r["risk"][role] for r in rows])
        call = risk >= .5
        models[role] = dict(brier=np.mean((risk-event)**2), ap=average_precision(event, risk),
                            tp=(event & call).sum(), fp=(~event & call).sum(),
                            lost=(base & event & ~call).sum())
    return dict(n=len(rows), events=event.sum(), models=models)


def summarize(rows):
    groups = dict(all=rows, held=[r for r in rows if r["held"]],
                  first=[r for r in rows if r["first"]],
                  early=[r for r in rows if r["read"] < 5])
    groups.update({axis: [r for r in rows if r["axis"] == j] for j, axis in enumerate(logs.AXES)})
    groups.update({name: [r for r in rows if r["index"]["carry"] == j]
                   for j, name in enumerate(PHASES)})
    sensitivity = {}
    for name in ("all", "held"):
        sensitivity[name] = {}
        for key in sorted({r["id"] for r in rows}):
            subset = [r for r in groups[name] if r["id"] != key]
            if subset:
                models = score(subset)["models"]
                sensitivity[name][key] = {k: m["brier"] for k, m in models.items()}
    return dict(scores={name: score(v) for name, v in groups.items()}, omission=sensitivity)


def observe(tapes, split):
    observer = Observer()
    rows, counts = [], {}
    for i, (key, tape) in enumerate(tapes):
        observer.begin()
        counts[key] = len(tape)
        for _, u, q in tape:
            completed = observer.tick(u, q, practice=i < split)
            if i >= split:
                rows.extend(dict(r, id=key, first=i == split) for r in completed)
    return rows, counts


def simulation(data):
    for r in data:
        origin = np.array(r["prefix"]["origin"][1:4])
        active = [t for t in r["trace"] if t["started"] and not t["stopped"]]
        tape = []
        if active:
            first = np.array(active[0]["encoder"])
            for i, t in enumerate(active):
                assert t["i"] == active[0]["i"] + i
                tape.append((1000*t["obs"]["now"], t["issued"][1:4]-origin, t["encoder"]-first))
        yield str(r["seed"]), tape


def match(rows, ref):
    saved = [r for r in ref["sets"]["resumed"]["rows"] if r["eligible"]]
    for r, old in zip(rows, saved, strict=True):
        assert (r["id"], r["read"]+1, r["axis"]) == (old["id"], old["t"], old["axis"])
        assert (r["held"], r["event"]) == (old["held"], old["actual"])
        assert abs(r["risk"]["base"]-old["local"][3]) < 1e-10


def approaches(q):
    """Map each material incoming step to its peer phase and reversal status."""
    v = np.diff(q, axis=0, prepend=q[:1])
    out = {}
    for i, j in zip(*np.nonzero(abs(v[:-1]) >= 2), strict=True):
        out[i, j] = dict(step=v[i, j], phase=phase(j, v[i, j], v[i], v[i-1]),
                         after=v[i+1, j], event=bool(v[i, j]*v[i+1, j] < 0 and abs(v[i+1, j]) >= 2))
    return out


def compare(trial, model):
    key, u, q, read, ack = trial
    q = np.rint(q / STEP).astype(int)
    actual = approaches(q)
    rows, extras = [], {}
    for (i, j), a in actual.items():
        rows.append(dict(id=key, read=i, axis=j, held=bool(np.array_equal(u[i-1], u[i])),
                         actual=a, estimates={}))
    for timing in ("nominal", "recorded"):
        x = response_shape.basis(u, *( (read, ack) if timing == "recorded" else () ))
        for label in ("original", "elbow"):
            name = label + "_" + timing
            y = np.rint(response_shape.predict(x, np.asarray(model[label])) / STEP).astype(int)
            forecast = approaches(y)
            extras[name] = [(i, j) for (i, j), f in forecast.items()
                            if f["event"] and ((i, j) not in actual or not actual[i, j]["event"]
                                               or actual[i, j]["step"] * f["step"] < 0)]
            lift = np.diff((y-q)*STEP, axis=0) @ response_shape.LEVER
            for r in rows:
                i, j = r["read"], r["axis"]
                f = forecast.get((i, j))
                r["estimates"][name] = dict(motion=f, lift_error=lift[i], next=y[i+1, j]-y[i, j])
    return rows, extras


def agreement(rows):
    out = dict(n=len(rows), turns=sum(r["actual"]["event"] for r in rows), models={})
    if not rows:
        return out
    for name in rows[0]["estimates"]:
        same = same_phase = true = 0
        err = []
        for r in rows:
            a, f = r["actual"], r["estimates"][name]
            m = f["motion"]
            err.append(abs(f["lift_error"]))
            if m and a["step"] * m["step"] > 0:
                same += 1
                same_phase += int(a["phase"] == m["phase"])
                true += int(a["event"] and m["event"])
        out["models"][name] = dict(same=same, same_phase=same_phase, true=true, mae_mm=np.mean(err))
    return out


def replay(trials, fits):
    rows, extra = [], {}
    for t in trials:
        part, extra[t[0]] = compare(t, fits)
        rows.extend(part)
    groups = dict(all=rows, held=[r for r in rows if r["held"]],
                  turns=[r for r in rows if r["actual"]["event"]],
                  isolated=[r for r in rows if r["actual"]["phase"] >= 2])
    groups.update({name: [r for r in rows if r["actual"]["phase"] == i]
                   for i, name in enumerate(PHASES)})
    return dict(rows=rows, scores={k: agreement(g) for k, g in groups.items()},
                extras=extra, false={k: sum(len(d[k]) for d in extra.values())
                                     for k in next(iter(extra.values()))})


def main():
    started = process_time()
    dest = ROOT/"results.json.gz"
    if dest.exists():
        raise FileExistsError(dest)
    paths = [Path(__file__), Path(peer_motion.__file__), DIST, SHAPE, ROOT/"PROTOCOL.md",
             servo_profile.PRIOR, *(Path(__file__).with_name(f"{name}.py") for name in
             ("servo_state", "servo_profile", "servo_distribution", "hold_forecast",
              "cross_axis", "feedback_motion", "opening_replay", "arm_profile", "response_shape"))]
    assert digest(ROOT/"PROTOCOL.md") == LOCK
    raw = logs.recorded()
    ref, weights = (json.loads(p.read_bytes()) for p in (DIST, SHAPE))
    h = sha256(raw.encode()).hexdigest()
    assert h == ref["digest"] == weights["digest"]
    tapes = list(logs.read(StringIO(raw)))
    assert [k for k, _ in tapes] == [str(i) for i in range(41, 59)]
    rows, counts = observe(tapes, 10)
    match(rows, ref)
    command = replay(list(response_shape.records(raw))[10:], weights["fits"])
    assert [(r["id"], r["read"], r["axis"], r["actual"]["phase"], r["actual"]["event"]) for r in
            command["rows"]] == [(r["id"], r["read"], r["axis"], r["index"]["carry"], r["event"])
                                 for r in rows]
    desk = dict(rows=rows, counts=counts, **summarize(rows))
    simulated, signals, scores = [], {}, []
    for group in range(4):
        src, cost = SIM/f"carry-{group}.json.gz", SIM/f"cost-carry-{group}.json"
        assert digest(src) == json.loads(cost.read_bytes())["pins"][str(src)]
        paths.extend([src, cost])
        data = json.loads(gzip.decompress(src.read_bytes()))
        part, counts = observe(list(simulation(data)), 1)
        simulated.extend(part)
        signals.update(counts)
        scores.append(score(part))
    sim = dict(rows=simulated, counts=signals, setups=scores, **summarize(simulated))
    pins = {str(p.resolve().relative_to(Path.cwd())): digest(p) for p in paths}
    pins[logs.SOURCE] = h
    payload = dict(pins=pins, cpu=process_time()-started, desk=desk, sim=sim, command=command)
    with dest.open("xb") as f:
        f.write(gzip.compress(json.dumps(payload, default=lambda x: x.tolist(),
                                         allow_nan=False).encode(), mtime=0))
    print(len(rows), len(simulated), payload["cpu"])


if __name__ == "__main__":
    main()
