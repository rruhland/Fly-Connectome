"""CL1818. Fixed optical histories and independent reconstruction of each joint law."""
from pathlib import Path

import numpy as np

from . import bounce_discovery_score as historical
from . import cycle_reserve_train as fit
from .cycle_reserve_train import ROOT, FIT, DONOR, motor, data, json, gzip
from .bounce_discovery_score import prior, source

ROLES = ("ordinary", "average", "governed", "active", "zero", "constant", "reverse", "frozen")
HISTORY = fit.old.ROOT / "results.json.gz"


def weights():
    learned, initial = (json.loads(path.read_bytes()) for path in (FIT, DONOR))
    assert data.pins(map(Path, learned["pins"])) == learned["pins"]
    assert learned["generic"] == initial["generic"]
    return dict(taps=np.array(learned["generic"]), w=learned["weights"], base=initial["average"]["weights"])


def control(x, frames, name, fit):
    j, original = motor.rate.clock(frames)
    if name == "ordinary" or j is None:
        return x, j, None, None
    if name == "average":
        clock = original
        steer = None
    else:
        key = "active" if name in ("frozen", "governed") else name
        clock, steer = motor.track(frames, j, key)
    basis = motor.rate.design(clock, fit["taps"])
    if name in ("average", "governed"):
        u, = motor.rate.controls(x, j, basis, [fit["base"]])
        steer = None
    else:
        u, = motor.controls(x, j, basis, steer, [fit["w"]])
    return u, j, clock, steer


def lateral(slot, h):
    """Truth for scoring only. Preserve even failed contacts at the end."""
    contacts = h[h[:, 3] > 0]
    slot["lateral"] = contacts[:, 5:7]
    slot["radius"] = contacts[:, 2]


def first(a, b):
    changed = np.flatnonzero((a != b).any(1))
    return int(changed[0]) if len(changed) else None


def evaluate(play, sim, e, row, control_row, fitted):
    p, = e["p"]
    assert control_row["seed"] == row["seed"]
    x = e["x0"]
    controls = [control(x, e["frames"], name, fitted) for name in ROLES]
    switch = controls[0][1]
    inputs = np.stack([c[0] for c in controls])
    assert np.all(inputs[:, :, :2] == x[:, :2])
    results = []
    for mode, terms in (("carry", inputs[:-1]), ("fixed", inputs[-1:])):
        state = np.repeat(e["state"][None], len(terms), axis=0)
        results.append(play(p, e, terms, state, learning=mode, detail=True))
        if mode == "fixed":
            assert np.all(state == e["state"])
    u, q = [np.vstack(values) for values in zip(*results, strict=True)]
    data.common.validate(e, u)
    np.testing.assert_array_equal(u[0], e["tape"])
    at = len(u[0]) if switch is None else e["r"]["start"] + switch
    assert np.all(u[:-1, :at] == u[0, :at])
    h = sim(p, u, e["setup"])
    slots = dict(zip(ROLES, historical.info(sim, e, row, u, q), strict=True))
    for i, name in enumerate(ROLES):
        slots[name]["first"] = first(u[i], u[0])
        lateral(slots[name], h[i])
    for role in ("ordinary", "average"):
        prev, trial = control_row["slots"][role], slots[role]
        for key in ("issued", "phases", "high_phases"):
            np.testing.assert_array_equal(trial[key], prev[key])
        np.testing.assert_allclose(trial["measured"], prev["measured"], atol=1e-9, rtol=0.)
    return dict(seed=row["seed"], level=p[109], onset=e["r"]["start"], stop=e["stop"],
                deadline=e["deadline"], offer=control_row["offer"], group=control_row["group"],
                switch=switch, slots=slots)


def main():
    files = fit.old.inputs() | set(data.common.inputs()) | {Path(__file__), FIT, DONOR, HISTORY,
             ROOT/"PROTOCOL.md", *(Path(m.__file__) for m in
             (fit, motor, source.screen, source, prior, prior.motion_quality, historical))}
    fitted = weights()
    previous = json.loads(gzip.decompress(HISTORY.read_bytes()))
    assert data.pins(map(Path, previous["pins"])) == previous["pins"]
    rows, panels = [], {}
    with data.engine.runtime() as (play, sim):
        for key, size in ((1770, 40), (1787, 24), (1755, 160)):
            originals = [r for r in previous["rows"] if r["panel"] == key]
            batch = []
            for (e, row), ref in zip(source.sources(files, str(key)), originals, strict=True):
                if key != 1755:
                    data.verify(e, row, play, sim)
                trial = evaluate(play, sim, e, row, ref, fitted)
                batch.append(dict(trial, panel=key))
            assert len(batch) == size
            rows.extend(batch)
            panels[key] = historical.groups(batch)
            historical.show(key, panels[key]["all"])
    panels["pooled"] = historical.groups(rows)
    historical.show("pooled", panels["pooled"]["all"])
    fit.save("screen.json.gz", files, rows=rows, panels=panels)


if __name__ == "__main__":
    main()
