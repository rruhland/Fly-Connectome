"""CL1496 causality, independent fit and archived branch checks."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.continual import motion_alternative_transfer as study
from scripts.continual import motion_alternative_losses as losses


def read(name):
    return json.loads(gzip.decompress((study.original.ROOT/f"{name}.json.gz").read_bytes()))


def test_folds_refit_and_seed_disjointness():
    data = json.loads((study.ROOT/"results.json").read_bytes())
    rows = data["experiments"]["cl1434_vision"]["rows"]
    ids = {g:{str(r["seed"]) for r in rows if r["room"] == g} for g in range(4)}
    prefixes, labels = read("public"), read("offsets")
    for g, held in ids.items():
        f = data["folds"][str(g)]
        assert held.isdisjoint(f["seeds"]) and len(held) == 8
        models, seeds = study.fit_other_rooms(ids, prefixes, labels, g)
        assert seeds == f["seeds"]
        for k, w in models.items():
            np.testing.assert_allclose(w, f["weights"][k], atol=1e-10)


def test_no_future_proposal_or_deadline_dependence():
    rows = read("public")["cl1434"]["142001"]
    f = json.loads((study.ROOT/"results.json").read_bytes())["folds"]["0"]
    models = {k:np.array(v) for k, v in f["weights"].items()}
    tape = np.zeros((60, 5), int)
    u, cut = study.actions(rows, tape, 4, 50, models)
    assert np.any(u[1, cut:25] != 0)
    tape[25:, 1:4] = 8
    v, _ = study.actions(rows, tape, 4, 40, models)
    np.testing.assert_array_equal(v[:, :25], u[:, :25])
    np.testing.assert_array_equal(v[0], tape)
    assert (v[:, 40:] == v[:, 39:40]).all()


def test_no_revision_no_edit():
    tape = np.zeros((15, 5), int)
    u, cut = study.actions([{}], tape, 2, 10, {})
    assert cut is None and np.all(u == 0)


def test_saved_controls_and_followup():
    d = json.loads((study.ROOT/"results.json").read_bytes())
    f = json.loads((study.ROOT/"losses.json").read_bytes())
    for file in (d, f):
        for path, digest in file["pins"].items():
            assert sha256(Path(path).read_bytes()).hexdigest() == digest
    for name, entry in d["experiments"].items():
        assert study.stats(entry["rows"]) == entry["stats"]
        assert entry["audit"]["branches"] == 96
        assert all(len(r["results"]) == 10 for r in entry["rows"])
        for r in entry["rows"]:
            for v in r["changes"].values():
                assert v["first"] is None or r["cut"] <= v["first"] < r["stop"]
            assert str(r["seed"]) not in d["folds"][str(r["room"])]["seeds"]
    for name, panel in f["data"].items():
        for key, entry in panel.items():
            assert losses.summary(entry["rows"]) == entry["stats"]
        totals = d["experiments"][f"{name}_vision"]["stats"]
        assert panel["renewed"]["stats"]["hits"] == [totals[k]["ordinary"]["hits"] for k in study.METHODS]
