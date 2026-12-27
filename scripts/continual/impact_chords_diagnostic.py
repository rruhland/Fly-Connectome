"""CL1838. Matched table memory deletion and archived command readout checks."""
import json
from pathlib import Path
from statistics import mean

import numpy as np

from . import impact_chords as optical

ROOT = optical.ROOT
ROLES = ("ordinary", "carry", "cold", "scalar", "frozen", "shuffle", "rise",
         "fixed", "shape", "blank", "opposite", "later", "earlier")
STEP = 360./4096.


def probe(data):
    """Keep information mass fixed while changing the estimated coefficient vector."""
    prior = np.array(data["priors"]["carry"])
    model = optical.Learner(dict(carry=prior))
    for row in data["rows"]["real"]:
        if "errors" in row:
            p = optical.Prefix(**row["prefix"])
            model.update(p, model.predict(p), row["ratio"], True)
    gram = model.gram["carry"]
    delta = np.linalg.solve(gram, model.rhs["carry"])
    masks = dict(full=[1]*4, intercept=[1, 0, 0, 0], slopes=[0, 1, 1, 1], none=[0]*4)
    out = {}
    for mode in ("refit", "held"):
        rows = []
        groups = {}
        for row in data["rows"]["probe"]:
            if row["group"] not in groups:
                m = optical.Learner(dict.fromkeys([*masks, "skip"], prior))
                for k, mask in masks.items():
                    m.gram[k] = gram.copy()
                    m.rhs[k] = gram @ (delta*np.array(mask))
                groups[row["group"]] = m
            m = groups[row["group"]]
            p = optical.Prefix(**row["prefix"])
            pred = m.predict(p)
            _, stamp, target = row["target"]
            errors = {k: p.height_at(v, stamp)-target for k, v in pred.items()}
            if mode == "refit":
                np.testing.assert_allclose([errors["full"], errors["skip"]],
                                           [row["errors"]["carry"], row["errors"]["skip"]])
                m.update(p, pred, row["ratio"], False)
            rows.append(dict(game=row["group"], key=row["key"], errors=errors))
        out[mode] = dict(rows=rows,
                         mae={k: mean(abs(r["errors"][k]) for r in rows)
                              for k in [*masks, "skip"]})
    return dict(delta=delta, gram=gram, **out)


def shifts(row, supplemental):
    if "prefix" not in row:
        return np.zeros(len(ROLES))
    pred = row["prediction"] | supplemental
    scale = 30.*2.*row["prefix"]["speed"]/(4.*optical.G)
    change = {k: np.tanh(scale*(v-.55)) for k, v in pred.items()}
    change.update(ordinary=0., opposite=-change["carry"], later=1., earlier=-1.)
    return np.array([change[k] for k in ROLES])


def donor(data):
    w = np.array(data["priors"]["carry"])
    w[0] = .55
    model = optical.Learner(dict(shape=w, blank=np.array([.55, 0., 0., 0.])))
    output = []
    for row in data["rows"]["sim"]:
        if not row["order"]:
            model = optical.Learner(model.priors)
        pred = {}
        if "prefix" in row:
            p = optical.Prefix(**row["prefix"])
            pred = model.predict(p)
            if "ratio" in row:
                model.update(p, pred, row["ratio"], True)
        output.append(dict(pred=pred, shift=shifts(row, pred)))
    return output


def retime(e, begin, end, change, pair, fit, law):
    """Evaluate the motor's three original timing-dependent terms at a changed horizon."""
    x = e["x"].copy()
    frames = list(e["frames"])
    if change:
        for j in range(begin, end):
            frame = frames[j]
            action, opening = frame["choice"], frame["opening"]
            h = action["originalH"]+change
            assert action["ratio"] == .55
            speed = opening["rise"]/opening["ratio"]
            def raw(response):
                return pair.run.fit.input_vector(h, speed, np.full(3, response), .55,
                                                 e["origin"], False) @ pair.BASE
            x[j, 2::11] = raw(.45)
            x[j, 3::11] = raw(.77)-x[j, 2::11]
            frames[j] = dict(frame, choice=dict(action, originalH=h))
    shifted = dict(e, frames=frames, x=x)
    base = pair.fit.baseline(shifted)
    return fit.apply(shifted, base, fit.basis(shifted), fit.projection(frames), law)[0]


def kinematics(a):
    if a.shape[1] < 4:
        return np.zeros((2, len(a)))
    speed = np.sqrt(np.mean(np.diff(a, axis=1)**2, axis=(1, 2)))*30
    jerk = np.sqrt(np.mean(np.diff(a, n=3, axis=1)**2, axis=(1, 2)))*30**3
    return np.array([speed, jerk/np.maximum(speed, 1.e-12)])


def replay(base, i, row, supplement, ref, constants, law, play, simulate):
    pair = base.pair
    record, = pair.read(base.source(i, "active"))
    assert record["seed"] == row["key"]
    state = base.old.audit.initial(record)["table"]
    p = base.mechanics(i, record, constants)
    with base.config(i, "active", base.folder(i)):
        e = pair.example(base.study.slot(i), record, p, "active")
    start, stop = e["r"]["start"], e["stop"]
    end = e["cut"]-start if start is not None else 0
    begin = end
    if "prefix" in row:
        first = next(d["gate"]["read"] for d in record["detections"] if d["gate"]["verified"])
        read = first+row["prefix"]["read"]
        begin = next((k for k, t in enumerate(e["frames"][:end])
                      if t["obs"]["now"] >= read-1.e-9), end)
        if begin < end:
            assert abs(e["frames"][begin]["obs"]["now"]-read) < 1.e-9
    rates = np.stack([retime(e, begin, end, v, pair, base.player.fit, law)
                      for v in supplement["shift"]])
    assert np.all(rates[:, :begin] == rates[0, :begin])
    assert np.all(rates[:, end:] == rates[0, end:])
    u, q = play(p, e, rates, np.repeat(state[None], len(rates), axis=0))
    base.checkup.common.validate(e, u)
    np.testing.assert_array_equal(u[0], e["tape"])
    np.testing.assert_allclose(q[0], [t["measured"][1:4] for t in record["trace"][16:]],
                               atol=1.e-8, rtol=0)
    n, h = base.checkup.common.grade(simulate, e, u)
    np.testing.assert_array_equal(n[:, 0], ref["phases"])
    np.testing.assert_array_equal(h[:, 0], ref["high_phases"])
    contact = simulate(p, u, e["setup"])
    np.testing.assert_allclose(contact[0, contact[0, :, 3] > 0, :5],
                               np.array(e["r"]["expected"]).reshape(-1, 5), atol=1.e-7, rtol=0)
    if start is not None:
        _, turns, issued, tail = base.checkup.common.base.motion.motion(e, q, u)
        measurement = kinematics(q[:, start:stop+1])
        command = kinematics(u[:, start-1:stop, 1:4]*STEP)
    else:
        turns = issued = tail = np.zeros(len(u))
        measurement = command = np.zeros((2, len(u)))
    changed = np.any(u != u[:1], axis=2)
    first_change = np.where(changed.any(1), np.argmax(changed, axis=1), -1)
    valid = first_change >= 0
    if valid.any():
        assert begin < end and (first_change[valid] >= start+begin).all()
        assert (first_change[valid] < e["cut"]).all()
    times = np.array([t["obs"]["now"] for t in record["trace"][16:]])
    before = valid & (times[first_change] < contact[0, 1, 3]) & (contact[0, 1, 3] > 0)
    return dict(seed=row["key"], active=start is not None, start=start, cut=e["cut"], stop=stop,
                eligible=end-begin, first_change=first_change, before=before, turns=turns,
                issued=issued, tail=tail, measured=measurement, command=command,
                pitch=u[:, :, 1:4].astype(int), phases=n, high_phases=h, **supplement)


def aggregate(rows):
    def stack(k):
        return np.stack([r[k] for r in rows])
    n, h = stack("phases"), stack("high_phases")
    nominal = n[:, 6]
    delta = nominal-nominal[:, :1]
    active = stack("active")
    changed = stack("first_change") >= 0
    u = stack("pitch")
    return dict(count=len(rows), eligible=int(sum(r["eligible"] > 0 for r in rows)),
                periods=int(sum(r["eligible"] for r in rows)),
                active=int(active.sum()), powers=nominal.sum(0), high=h[:, 6].sum(0),
                reaches=np.stack([(nominal >= j).sum(0) for j in (1, 2, 3, 4, 8)]),
                median=np.median(nominal, axis=0),
                floor=n.min(1).sum(0), strong=h.min(1).sum(0),
                shifted=changed.sum(0), before=stack("before").sum(0),
                gain=np.maximum(delta, 0).sum(0), loss=np.maximum(-delta, 0).sum(0),
                displaced=((nominal == 0) & (nominal[:, :1] > 0)).sum(0),
                differs_from_carry=np.any(u != u[:, 1:2], axis=(2, 3)).sum(0),
                shape_vs_blank=int(np.any(u[:, 8] != u[:, 9], axis=(1, 2)).sum()),
                tail_peak=stack("tail").max(0), turns=stack("turns").sum(0),
                issued=stack("issued").sum(0), measured=stack("measured")[active].mean(0),
                command=stack("command")[active].mean(0))


def main():
    # Only the evaluator needs the older simulation and rendering adapters.
    from . import repeat_land_score as base
    path = ROOT/"results.json.gz"
    results = optical.read(path)
    deletion = probe(results)
    print("Desk delta", deletion["delta"], deletion["refit"]["mae"], deletion["held"]["mae"], flush=True)
    extra = donor(results)
    files = [path, Path(__file__), ROOT/"DIAGNOSTIC.md", *base.study.inputs(),
             *base.pair.run.sources(), *map(Path, results["pins"]),
             *(Path(m.__file__) for m in (base, base.pair, base.old, base.checkup.common,
              base.pair.train.films.film, base.pair.fit, base.pair.fit.prior, base.pair.fit.law,
              base.pair.fit.motor, base.pair.fit.timing, base.checkup.common.base.motion))]
    assert base.src.pins(list(map(Path, results["pins"]))) == results["pins"]
    refs = []
    for j in range(8):
        path = base.ROOT/f"check-{j}.json.gz"
        original = base.pair.read(path)
        assert base.src.pins(list(map(Path, original["pins"]))) == original["pins"]
        refs.extend(original["rows"])
        files.append(path)
    constants = base.old.archive.sim.constants()
    law = np.array(json.loads(base.player.FIT.read_bytes())["w"])[None]
    rows = []
    with base.pair.runtime() as (play, simulate):
        for i, (row, addition, ref) in enumerate(zip(results["rows"]["sim"], extra, refs, strict=True)):
            rows.append(replay(base, i, row, addition, ref["active"], constants, law, play, simulate))
            if i%6 == 5:
                print(i, base.pair.cpu(), flush=True)
    subsets = dict(all=rows, first=rows[::6], later=[r for i, r in enumerate(rows) if i%6],
                   repeat=[r for i, r in enumerate(rows) if i%6 in (1, 2, 4)],
                   change=rows[3::6], restore=rows[5::6])
    summary = {k: aggregate(v) for k, v in subsets.items()}
    print(ROLES, summary["all"])
    out = dict(deletion=deletion, roles=ROLES, rows=rows, stats=summary, pins=base.src.pins(files))
    base.write(ROOT/"diagnostic.json.gz", out)
    print(base.pair.cpu())


if __name__ == "__main__":
    main()
