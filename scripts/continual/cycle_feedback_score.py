"""CL1801. Matched replay under each public clock, readout and arm update rule."""
import json
from pathlib import Path

import numpy as np

from . import motion_quality
from .cycle_feedback_data import (ROOT, common, cpu, engine, examples, fit, inputs,
                                  motor, pins, prepare, verify, write, records)

ROLES = ("ordinary", "phase", "first", "score", "ordinary_fixed", "phase_fixed")
FIT = ROOT/"fit.json"


def proposals(e, weights):
    phase, score = [np.asarray(weights[k]["weights"]) for k in ("recovery", "score")]
    x = e["x0"]
    active, plain = motor.rates(x, e["phase"], np.stack([phase, score]))
    first, = motor.rates(x, e["fixed"], phase[None])
    return np.stack([x, active, first, plain, x, active])


def play_all(play, e, weights):
    x = proposals(e, weights)
    p, = e["p"]
    assert (x[:, :, :2] == x[0, :, :2]).all()
    assert ((x[:, :, 1] >= -1.e-8) & (x[:, :, 1] <= .12000001)).all()
    u, q = [], []
    for controls, mode in ((x[:4], "carry"), (x[4:], "fixed")):
        state = np.repeat(e["state"][None], len(controls), axis=0)
        tape, receipt = play(p, e, controls, state, learning=mode, detail=True)
        if mode == "fixed":
            assert (state == e["state"]).all()
        u.append(tape)
        q.append(receipt)
    u, q = np.vstack(u), np.vstack(q)
    common.validate(e, u)
    np.testing.assert_array_equal(u[0], e["tape"])
    if e["phase"].any():
        start = e["r"]["start"]+int(np.flatnonzero(e["phase"][:, 0])[0])
    else:
        start = len(u[0])
    assert (u[:4, :start] == u[0, :start]).all() and (u[5, :start] == u[4, :start]).all()
    return u, q, start


def movement(u, q, start, stop, row):
    """Matched duration, with the same pan and roll as the original optical film."""
    if start is None:
        return None
    issued = u*motor.STEP
    measured = np.asarray([t["measured"] for t in row["trace"][16:]], float)
    measured[:, 1:4] = q
    t = slice(start-1, min(len(q), stop+1))
    out = dict(length=len(q[t]), tail_frames=max(0, min(len(q)-stop-1, 15)),
               tail=float(np.linalg.norm(np.diff(measured[stop:stop+16], axis=0), axis=1).sum()))
    for name, series in (("issued", issued[t]), ("measured", measured[t])):
        axes = motion_quality.score(np.arange(len(series))/30., series, motion_quality.AXES)
        out[name] = dict(axes=axes, rapid=fit.turns(series[None])[0],
                         pitch=fit.turns(series[None, :, 1:4])[0])
    return out


def impact_states(h, count, u, q, clock):
    """Diagnostic only. Compare command displacement on consecutive powered contacts."""
    states = []
    for c in h[1:count+1]:
        j = records.preceding(clock, c[3])
        states.append(dict(t=c[3], command=u[j, 1:4], measured=q[j]/motor.STEP))
    return states


def evaluate(e, row, weights, expected, play, sim):
    p, = e["p"]
    u, detail, start = play_all(play, e, weights)
    q = detail[:, :, :3]
    clock = np.array([t["obs"]["now"] for t in row["trace"][16:]])
    nominal = sim(p, u, e["setup"])
    n, high = common.grade(sim, e, u)
    np.testing.assert_array_equal(n[:, 0], expected)
    np.testing.assert_array_equal(n[6], engine.run.fit.prev.count(nominal, e["deadline"]))
    drift = motor.forecast_drift(e, u, q)
    out = dict(seed=row["seed"], level=p[109], enabled=bool(e["phase"].any()), at=start,
               onset=e["r"]["start"], stop=e["stop"], deadline=e["deadline"], cues=e["cross"],
               phase=e["phase"], slots=[])
    for i, role in enumerate(ROLES):
        gain = 4 if i == 5 else 0
        changes = np.flatnonzero((u[i] != u[gain]).any(axis=1))
        out["slots"].append(dict(role=role, changes=len(changes), first=int(changes[0]) if len(changes) else None,
                                 pitch=u[i, :, 1:4].astype(int), measured=q[i],
                                 body=detail[i, :, 3:6], phases=n[:, i], high_phases=high[:, i],
                                 hits=n[6, i], high=high[6, i], floor=n[:, i].min(), strong=high[:, i].min(),
                                 heights=motor.heights(nominal[i], e["deadline"]),
                                 contacts=nominal[i, :, :5], drift=drift[i],
                                 complete=impact_states(nominal[i], n[6, i], u[i], q[i], clock),
                                 motion=movement(u[i], q[i], e["r"]["start"], e["stop"], row)))
    return out


def displacement(a, b):
    d = np.asarray(a)-np.asarray(b)
    return dict(gained=d.clip(min=0).sum(), lost=(-d).clip(min=0).sum(), net=d.sum(),
                omit=d.sum()-d.max(initial=0), lost_openings=((np.asarray(a) == 0) & (np.asarray(b) > 0)).sum())


def summarize(rows):
    if not rows:
        return None
    summary = {}
    hits = np.array([[s["hits"] for s in r["slots"]] for r in rows])
    for i, role in enumerate(ROLES):
        trials = [r["slots"][i] for r in rows]
        motion = [t["motion"] for t in trials if t["motion"]]
        values = {k: sum(t[k] for t in trials) for k in ("hits", "heights", "high", "floor", "strong")}
        values.update(n=len(rows), enabled=sum(r["enabled"] for r in rows), median=np.median(hits[:, i]),
                      depth=[sum(hits[:, i] >= j) for j in (1, 2, 3, 4, 8)],
                      changed=sum(t["first"] is not None for t in trials),
                      vs_original=displacement(hits[:, i], hits[:, 0]),
                      phase_vs_this=displacement(hits[:, 1], hits[:, i]))
        records = [pair for t in trials for pair in t["drift"]]
        values.update(pairs=len(records), drift=np.mean(records, axis=0) if records else None)
        for channel in ("issued", "measured"):
            eligible = [t for t in motion if t[channel]["axes"]["arm"]["jerk_per_speed"] is not None]
            values[channel] = dict(eligible=len(eligible),
                rapid=sum(t[channel]["rapid"] for t in motion), pitch=sum(t[channel]["pitch"] for t in motion),
                reversals=sum(t[channel]["axes"]["arm"]["reversals"] for t in motion),
                **{k: np.average([t[channel]["axes"]["arm"][k] for t in eligible],
                                 weights=[t["length"]-1 for t in eligible]) if eligible else None
                   for k in ("speed", "jerk_per_speed", "jerk")})
        values.update(peak=max((t["tail"] for t in motion), default=None),
                      full=sum(t["tail_frames"] == 15 for t in motion))
        summary[role] = values
    return summary


def main():
    fit_data = json.loads(FIT.read_bytes())
    assert pins(map(Path, fit_data["pins"])) == fit_data["pins"]
    files = inputs() | {FIT, Path(__file__), Path(motion_quality.__file__)}
    panels, holds = {}, []
    with engine.runtime() as (play, sim):
        for key in (1770, 1787):
            rows = []
            for f, row, expected in examples(key, files):
                if f is None:
                    assert not any(t["choice"] or t["started"] for t in row["trace"])
                    holds.append(row["seed"])
                    continue
                e = prepare(key, f, row)
                verify(e, row, play, sim)
                rows.append(evaluate(e, row, fit_data["fits"], expected, play, sim))
            stats = {"all": summarize(rows), "enabled": summarize([r for r in rows if r["enabled"]]),
                     "weak": summarize([r for r in rows if r["level"] == .62]),
                     "lively": summarize([r for r in rows if r["level"] == .78])}
            panels[key] = dict(rows=rows, stats=stats)
            print(key, cpu(), flush=True)
            for role, m in stats["all"].items():
                print(role, *(m[k] for k in ("hits", "heights", "high", "floor", "depth")),
                      m["measured"]["pitch"], m["issued"]["pitch"], m["drift"], flush=True)
    assert len(holds) == 4 and [len(p["rows"]) for p in panels.values()] == [40, 24]
    write("results.json.gz", dict(panels=panels, holds=holds, roles=ROLES), files)


if __name__ == "__main__":
    main()
