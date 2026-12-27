"""CL1812. Fixed-film mechanical screen of nine matched direct motors."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import bounce_discovery_fit as learn
from . import cycle_feedback_clock as source, cycle_feedback_score as prior
from .bounce_discovery_fit import ROOT, data, motor

FIT = ROOT / "fit.json"
ROLES = ("ordinary", "individual", "average", "substitute", "ready", "clock", "phase",
         "ordinary_fixed", "individual_fixed")


def laws(e, switch, clock, taps, fitted, old):
    x = e["x0"]
    if switch is None:
        return np.repeat(x[None], len(ROLES), axis=0)
    ready = e["state"][:24].reshape(3, 8)
    generic = np.asarray(fitted["generic"])
    c = motor.clock(e["frames"], False)[1]

    def rate(w, role="individual", rows=clock):
        return motor.controls(x, switch, motor.design(rows, w), [fitted[role]["weights"]])[0]

    phase = data.motor.rates(x, e["phase"], old[None])[0]
    fixed = rate(ready)
    return np.stack([x, rate(taps), rate(generic, "average"), rate(generic),
                     fixed, rate(taps, rows=c), phase, x, fixed])


def summarize(rows):
    if not rows:
        return None
    table = {}
    for role in rows[0]["slots"]:
        trials = [r["slots"][role] for r in rows]
        totals = {k: sum(s[k] for s in trials) for k in ("hits", "high", "floor", "strong", "rises")}
        for field in ("hits", "rises"):
            a = np.array([s[field] for s in trials])
            totals[field+"_depth"] = [(a >= k).sum() for k in (1, 2, 3, 4, 8)]
            totals[field+"_median"] = np.median(a)
            totals[field+"_max"] = a.max()
            totals[field+"_vs"] = {base: prior.displacement(a, [r["slots"][base][field] for r in rows])
                                  for base in rows[0]["slots"]}
        active = [s["motion"] for s in trials if s["motion"]]
        totals.update(n=len(rows), enabled=sum(r["switch"] is not None for r in rows),
                      changes=sum(s.get("first") is not None for s in trials),
                      tail=max((m["tail"] for m in active), default=None),
                      tails=sum(m["tail_frames"] == 15 for m in active))
        for channel in ("issued", "measured"):
            eligible = [s for s in active if s[channel]["axes"]["arm"]["jerk_per_speed"] is not None]
            mean = {k: np.average([s[channel]["axes"]["arm"][k] for s in eligible],
                                 weights=[s["length"]-1 for s in eligible]) if eligible else None
                    for k in ("jerk_per_speed", "speed", "jerk")}
            totals[channel] = dict(**mean, eligible=len(eligible),
                                   pitch=sum(s[channel]["pitch"] for s in active),
                                   rapid=sum(s[channel]["rapid"] for s in active),
                                   turns=sum(s[channel]["axes"]["arm"]["reversals"] for s in active))
        table[role] = totals
    return table


def groups(rows):
    splits = {"all": rows, "weak": [r for r in rows if r["level"] < .7],
              "lively": [r for r in rows if r["level"] >= .7], "first": [r for r in rows if not r["offer"]],
              "later": [r for r in rows if r["offer"]]}
    return {label: summarize(items) for label, items in splits.items()}


def info(sim, e, row, u, q):
    p, = e["p"]
    n, high = data.common.grade(sim, e, u)
    h = sim(p, u, e["setup"])
    np.testing.assert_array_equal(n[6], data.engine.run.fit.prev.count(h, e["deadline"]))
    rise = data.motor.heights(h, e["deadline"])
    out = []
    for i, tape in enumerate(u):
        out.append(dict(hits=n[6, i], high=high[6, i], floor=n[:, i].min(), strong=high[:, i].min(),
                        phases=n[:, i], high_phases=high[:, i], rises=rise[i], contacts=h[i, :, :5],
                        issued=tape.astype(int), measured=q[i, :, :3], body=q[i, :, 3:6],
                        motion=prior.movement(tape, q[i, :, :3], e["r"]["start"], e["stop"], row)))
    return out


def evaluate(play, sim, e, row, control, fitted, old):
    p, = e["p"]
    assert control["seed"] == row["seed"]
    x = e["x0"]
    _, ref = play(p, e, x[None], e["state"][None].copy(), detail=True)
    switch, clock, taps = learn.entry(e, ref[0])
    inputs = laws(e, switch, clock, taps, fitted, old)
    assert np.all(inputs[:, :, :2] == x[:, :2])
    assert ((x[:, 1] >= -1e-8) & (x[:, 1] < .12000001)).all()
    results = []
    for mode, controls in (("carry", inputs[:-2]), ("fixed", inputs[-2:])):
        state = np.repeat(e["state"][None], len(controls), axis=0)
        results.append(play(p, e, controls, state, learning=mode, detail=True))
        if mode == "fixed":
            assert np.all(state == e["state"])
    u, q = [np.vstack(values) for values in zip(*results, strict=True)]
    data.common.validate(e, u)
    np.testing.assert_array_equal(u[0], e["tape"])
    at = len(u[0]) if switch is None else e["r"]["start"] + switch
    assert np.all(u[:-2, :at] == u[0, :at]) and np.all(u[-1, :at] == u[-2, :at])
    slots = dict(zip(ROLES, info(sim, e, row, u, q), strict=True))
    for i, name in enumerate(ROLES):
        base = -2 if name.endswith("_fixed") else 0
        changed = np.flatnonzero((u[i] != u[base]).any(1))
        slots[name]["first"] = int(changed[0]) if len(changed) else None
    for role, j in (("ordinary", 0), ("phase", int(switch is not None)), ("ordinary_fixed", 4)):
        prev = control["slots"][j]
        trial = slots[role]
        np.testing.assert_array_equal(trial["issued"][:, 1:4], prev["pitch"])
        for key in ("phases", "high_phases"):
            np.testing.assert_array_equal(trial[key], prev[key])
        np.testing.assert_allclose(trial["measured"], prev["measured"], atol=1e-9, rtol=0.)
    return dict(seed=row["seed"], level=p[109], onset=e["r"]["start"], stop=e["stop"],
                deadline=e["deadline"], offer=control.get("offer", 0), group=control.get("group"),
                switch=switch, clock=clock, taps=taps, slots=slots)


def show(label, table):
    for role, t in table.items():
        print(label, role, t["hits"], t["rises"], t["high"], t["floor"], t["hits_depth"],
              t["issued"]["pitch"], t["measured"]["pitch"], t["hits_vs"]["ordinary"]["omit"],
              flush=True)


def main():
    files = learn.inputs() | set(data.common.inputs()) | {Path(__file__), FIT, source.PERIOD,
             prior.FIT, source.screen.SOURCE, Path(source.screen.__file__), Path(source.__file__),
             Path(prior.__file__), Path(prior.motion_quality.__file__)}
    fitted = json.loads(FIT.read_bytes())
    old = np.asarray(json.loads(prior.FIT.read_bytes())["fits"]["recovery"]["weights"])
    controls, archive = [json.loads(gzip.decompress(f.read_bytes())) for f in (source.screen.SOURCE, source.PERIOD)]
    for record in [fitted, controls, archive]:
        assert data.pins(map(Path, record["pins"])) == record["pins"]
    originals = {int(k): value["rows"] for k, value in controls["panels"].items()}
    originals[1755] = archive["rows"]
    holds, rows, panels = [], [], {}
    with data.engine.runtime() as (play, sim):
        for key, size in ((1770, 40), (1787, 24), (1755, 160)):
            if key == 1770:
                for f, record, _ in data.examples(key, files):
                    if f is None:
                        assert not any(t["started"] or t["choice"] for t in record["trace"])
                        holds.append(record["seed"])
            batch = []
            for i, ((e, row), ref) in enumerate(zip(source.sources(files, str(key)), originals[key], strict=True)):
                if key != 1755:
                    data.verify(e, row, play, sim)
                t = evaluate(play, sim, e, row, ref, fitted, old)
                if key == 1787:
                    t.update(offer=i % 4, group=i // 4)
                batch.append(dict(t, panel=key))
            assert len(batch) == size
            rows.extend(batch)
            panels[key] = groups(batch)
            show(key, panels[key]["all"])
    assert len(holds) == 4
    panels["pooled"] = groups(rows)
    show("pooled", panels["pooled"]["all"])
    learn.save("results.json.gz", files, rows=rows, panels=panels, holds=holds)


if __name__ == "__main__":
    main()
