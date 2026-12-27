"""CL1720. Can the change in encoder motion identify the change in departure?"""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .contact_closure import ROOT, prior, instrument, simulate
from . import cl1461_credit as rigid, motion_alternative as motion


def jacobian(p):
    ready, coef = p[:5], p[5:31].reshape(-1, 2)
    def pose(q):
        center, n = rigid.pose(q, 0., coef)
        return (center + .006 * n)[1]
    step = np.eye(5)[1:4] * 1e-6
    return np.array([(pose(ready + h) - pose(ready - h)) / 2e-6 for h in step])


def component(q, clock, J):
    def at(t):
        i = int(np.floor(t))
        assert 0 <= i < len(q) - 1
        step = q[i + 1] - q[i]
        return (q[i] + (t - i) * step).sum(), 30 * step
    one, v = at(clock[0])
    two, w = at(clock[1])
    tilt = (.6 + .79) * 1.65 * two - .4 * 1.5 * one
    sweep = .4 * (w - v)
    return dict(tilt=tilt, surface=sweep @ J, both=tilt + sweep @ J,
                swapped=tilt + sweep @ J[::-1], zero=0.)


def public(trace):
    t = []
    for phase in (0, 1):
        x = next((s for s in trace if s["choice"] and s["estimate"] and s["effect"]["n"] == phase), None)
        if x is None:
            return None
        # The tape starts at the first read after release, 16 after the trace origin.
        t.append((x["estimate"] - .5) * 30 - 1.)
    return t


def compare(replay, records, tape, film, trace, original):
    p = np.array(film["params"])
    p[31:58] = tape["response"]
    J = jacobian(p)
    public_time = public(trace)
    measures = []
    for j, item in enumerate(records):
        assert item["seed"] == tape["seed"] == film["seed"]
        if item["native"] is None:
            return None
        u = np.array(film["tape"])
        u[:, 1:4] = tape["pitch"][j]
        h, contacts = simulate(replay, p, u)
        assert item["native"]["vy"] == contacts[1]["outgoing"][1]
        ticks = h[:2, 3] * 30 - p[107]
        encoder = np.floor(motion.measured(p, u)[:, 1:4] / motion.STEP + .5) * motion.STEP
        if original and j == 0:
            np.testing.assert_array_equal(encoder[:-1], [t["encoder"] for t in trace[16:]])
        q = np.deg2rad(encoder)
        measures.append(dict(actual=component(q, ticks, J), ticks=ticks.tolist(),
                             public=component(q, public_time, J) if public_time else None))
    a, b = records
    changes = {}
    for clock in ("actual", "public"):
        x, y = [v[clock] for v in measures]
        changes[clock] = {k: y[k] - x[k] for k in x} if x else None
    change = b["native"]["vy"] - a["native"]["vy"]
    return dict(seed=a["seed"], group=a["group"], arm=a["arm"], change=change,
                same_first=a["contacts"][0]["outgoing"] == b["contacts"][0]["outgoing"],
                actual=[m["ticks"] for m in measures], public=public_time, estimates=changes)


def stats(rows):
    table = {}
    for clock in ("actual", "public"):
        z = [r for r in rows if r["estimates"][clock]]
        if not z:
            continue
        target = np.array([r["change"] for r in z])
        table[clock] = {}
        for mode in z[0]["estimates"][clock]:
            y = np.array([r["estimates"][clock][mode] for r in z])
            err = abs(y - target) * 1000
            table[clock][mode] = dict(n=len(z), mae=float(err.mean()), sign=int(sum(target*y > 0)),
                                      nonzero=int(sum(target != 0)), ties=int(sum(y == 0)),
                                      by_camera=[float(err[[r["group"] == g for r in z]].mean())
                                                 for g in range(4)])
    return table


def main():
    from . import sliding_impact as fork
    result = ROOT / "results.json.gz"
    files = [result, ROOT / "ENCODERS.md", Path(__file__), Path(rigid.__file__), Path(motion.__file__)]
    data = prior.read(result)
    assert prior.pins(map(Path, data["pins"])) == data["pins"]
    tapes = prior.read(prior.TAPES)
    films = {z["seed"]: z for z in prior.read(prior.FILMS)["rows"]}
    traces = {}
    for g in range(4):
        f = ROOT.parent / f"cl1693_response_trial/erase-{g}.json.gz"
        files.append(f)
        traces.update({x["seed"]: x["trace"] for x in prior.read(f)[:-1]})
    rows, summary = {}, {}
    with patch.object(fork, "source", return_value=instrument(fork.source())), fork.runtime() as replay:
        for key, panel in data["rows"].items():
            rows[key] = []
            lively = [x for x in tapes["data"][key] if x["level"] > .7]
            for a, b, t in zip(panel["prior"], panel["signed"], lively, strict=True):
                seed = t["seed"]
                pair = compare(replay, (a, b), t, films[seed], traces[seed], key == "original")
                if pair:
                    rows[key].append(pair)
            summary[key] = dict(all=stats(rows[key]), same=stats([r for r in rows[key] if r["same_first"]]))
    output = dict(rows=rows, summary=summary, pins=prior.pins(files), cpu=motion.cpu_time())
    with (ROOT / "encoders.json").open("x") as stream:
        json.dump(output, stream, allow_nan=False)
        stream.write("\n")
    print(output["cpu"])


if __name__ == "__main__":
    main()
