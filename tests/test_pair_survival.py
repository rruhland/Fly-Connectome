import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import table_observer  # noqa: F401
from scripts.continual import pair_survival as study


def sample():
    h = np.zeros((3, 6, 5, 7))
    h[..., 0] = .051
    h[..., 1] = .045
    h[..., 3] = .5
    h[:, 1, 2, 1] = .040
    h[:, 2, 2, 1] = .025
    h[:, 3, 2, 0] = .05
    h[:, 4, 1, 3] = 1.
    h[:, 5, 1, 1] = .075
    return h


def test_feedback_both_and_margins():
    a, n = study.feedback(sample(), 1., "survival")
    b, m = study.feedback(sample(), 1., "point")
    np.testing.assert_array_equal(n, m)
    np.testing.assert_array_equal(n[0], [3, 1, 1, 1, 0, 3])
    assert b[1]==b[2]==b[3] and a[1]>a[2]>a[3]
    assert a[0]==a[5] and b[0]==b[5]
    with pytest.raises(ValueError):
        study.feedback(sample(), 1., "hindsight")


def test_first_passive_impact_gives_no_reward():
    h = sample()
    a, _ = study.feedback(h, 1., "survival")
    h[:, :, 0] = 0.
    b, _ = study.feedback(h, 1., "survival")
    np.testing.assert_array_equal(a, b)


def load(name):
    return json.loads(gzip.decompress((Path("artifacts/cl1856_pair_survival")/name).read_bytes()))["models"]


def test_practice_budget_and_fit():
    a, b = load("fit.json.gz").values()
    assert len(a["log"])==len(b["log"])==32
    assert [r["n"] for r in a["log"]]==[r["n"] for r in b["log"]]
    assert [z["log"][-1]["best"][3] for z in (a,b)]==[6,3]
    for x in a,b:
        assert x["w"]==x["log"][-1]["w"]


def test_matched_choices_and_primary_outcome():
    a, b = load("results.json.gz").values()
    assert a["total"]["ordinary"]==b["total"]["ordinary"]
    for k, p in a["panels"].items():
        for x, y in zip(p["rows"], b["panels"][k]["rows"], strict=True):
            assert x["seed"]==y["seed"] and x["choice"][:5]==y["choice"][:5]
    assert a["total"]["carry"]["n"]==112
    assert b["total"]["carry"]["n"]==111
    assert a["total"]["carry"]["weak"]==a["total"]["ordinary"]["weak"]
    assert a["total"]["carry"]["reach"][1]==33
