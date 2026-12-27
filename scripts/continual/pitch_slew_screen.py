"""CL1827. Mechanical transfer with the CL1818 phase reference checked exactly."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import pitch_slew_fit as fit
from .pitch_slew_fit import data, motor, original, historical, ROOT, FIT, study
from .cycle_reserve_screen import source

HISTORY = study.ROOT/"screen.json.gz"


def roles():
    fitted = json.loads(FIT.read_bytes())
    assert data.pins(map(Path, fitted["pins"])) == fitted["pins"]
    shared, axis = [fitted["best"][k]["setting"] for k in ("shared", "axis")]
    return dict(ordinary=fit.STANDARD, phase=fit.BASE, shared=shared, axis=axis,
                same_axis=("axis", *shared[1:]), shift=("shared", 0., shared[2]), frozen=shared)


def evaluate(play, sim, e, row, control_row, fitted, settings):
    p, = e["p"]
    assert control_row["seed"] == row["seed"]
    x = e["x0"]
    inputs, switch, _ = motor.inputs(x, e["frames"], fitted, settings.values())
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
    slots = dict(zip(settings, historical.info(sim, e, row, u, q), strict=True))
    for i, name in enumerate(settings):
        slots[name]["first"] = original.first(u[i], u[1])
    for role, reference in (("ordinary", "ordinary"), ("phase", "governed")):
        prev, trial = control_row["slots"][reference], slots[role]
        for key in ("issued", "phases", "high_phases"):
            np.testing.assert_array_equal(trial[key], prev[key])
        np.testing.assert_allclose(trial["measured"], prev["measured"], atol=1.e-9, rtol=0.)
    return dict(seed=row["seed"], level=p[109], onset=e["r"]["start"], stop=e["stop"],
                deadline=e["deadline"], offer=control_row["offer"], group=control_row["group"],
                switch=switch, slots=slots)


def main():
    files = set(fit.inputs()) | set(data.common.inputs()) | {Path(__file__), FIT, HISTORY,
            Path(fit.__file__), Path(source.screen.__file__), Path(source.__file__)}
    settings, fitted = roles(), original.weights()
    previous = json.loads(gzip.decompress(HISTORY.read_bytes()))
    assert data.pins(map(Path, previous["pins"])) == previous["pins"]
    rows, panels = [], {}
    with fit.runtime() as (play, sim):
        for key, size in ((1770, 40), (1787, 24), (1755, 160)):
            originals = [r for r in previous["rows"] if r["panel"] == key]
            batch = []
            for (e, row), ref in zip(source.sources(files, str(key)), originals, strict=True):
                if key != 1755:
                    data.verify(e, row, play, sim)
                trial = evaluate(play, sim, e, row, ref, fitted, settings)
                batch.append(dict(trial, panel=key))
            assert len(batch) == size
            rows.extend(batch)
            panels[key] = historical.groups(batch)
            historical.show(key, panels[key]["all"])
    panels["pooled"] = historical.groups(rows)
    historical.show("pooled", panels["pooled"]["all"])
    fit.save(ROOT/"screen.json.gz", files, rows=rows, panels=panels)


if __name__ == "__main__":
    main()
