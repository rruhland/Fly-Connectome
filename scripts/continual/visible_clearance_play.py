"""CL1853. Reissue CL1818 governed pitch on CL1813 or run responsive simulation."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import visible_clearance_screen as screen, cycle_reserve_govern as governor
from .visible_clearance_screen import ROOT, base, pair, films
from .cycle_reserve_govern import trial, old, verify

RESULT = ROOT/"screen.json.gz"


def inputs():
    return [*screen.inputs(), *governor.study.inputs(), RESULT, Path(__file__), governor.JS,
            *(Path(m.__file__) for m in (governor, verify, governor.fit, governor.screen,
                                         verify.shaft_learning, governor.data, base.study))]


def folder(i):
    return ROOT/"camera"/str(i//24)


def mode(i):
    return "active" if i < 48 else "select"


@contextmanager
def config(i, fit):
    policy = dict(w=fit["base"], generic=fit["taps"].tolist())
    with base.config(i, mode(i), folder(i)), patch.multiple(
            trial, JS=governor.JS, policy=lambda: np.array(policy, dtype=object)):
        yield


def plans(files, play, fit):
    previous = pair.read(RESULT)
    assert previous["advance"]
    pins = {k: v for k, v in previous["pins"].items() if k != screen.SOURCE}
    assert films.src.pins(list(map(Path, pins))) == pins
    cases, _ = films.records("original", files)
    entries = []
    for i, meta in enumerate(cases):
        path = base.source(i, "prior")
        files.append(path)
        row, = pair.read(path)
        state, p = np.asarray(meta["state"]), np.asarray(meta["params"])
        assert meta["seed"] == row["seed"]
        with config(i, fit):
            first = governor.compare(base.study.slot(i), row, p, state, fit, play)
        entries.append(first)
    return entries


def main():
    files = inputs()
    fit = governor.screen.weights()
    with pair.runtime() as (play, _):
        first = plans(files, play, fit)
    pins = films.src.pins(files)
    print("New responsive comparisons", sum(j is not None for j in first), "plus four holds", flush=True)
    for i in range(52):
        if i < 48 and first[i] is None:
            continue
        folder(i).mkdir(exist_ok=True, parents=True)
        slot = base.study.slot(i)
        cost = folder(i)/f"cost-{mode(i)}-{slot}.json"
        if not cost.exists():
            with config(i, fit):
                trial.generate(slot, mode(i), pins)
    base.write(ROOT/"generation.json.gz", dict(pins=pins, first=first, cpu=pair.cpu()))


if __name__ == "__main__":
    main()
