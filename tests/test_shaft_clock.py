from copy import deepcopy
import gzip
import json

import numpy as np
import pytest

from scripts.continual import shaft_clock as actor
from scripts.continual import shaft_clock_review as review, shaft_clock_score as study


def test_static_and_missing_motion_have_no_lag_information():
    t = np.linspace(0,1,30)
    assert not actor.align((t,np.zeros_like(t),t,np.cos(t)))["fitted"]
    assert actor.align(None,.041)["age"] == .041


@pytest.mark.parametrize("delay", (.035, .072))
def test_delay_with_unknown_constant_offset_and_scale(delay):
    t = np.arange(37)/30
    depth = 17*np.sin(15*t)
    stamps = t[4:]-.012
    y = np.interp(stamps-delay,t,depth)*1.04+27.
    info = actor.align((t,depth,stamps,y))
    assert info["fitted"]
    assert info["age"] == pytest.approx(delay,abs=.002)


def test_failed_observations_do_not_teach():
    c = actor.Clock()
    c.learn([], [])
    assert not c.lessons and not c.vertical_sum.any()


def test_forward_deadlines_and_hidden_laws():
    movie = study.load(study.pair("fresh",0)[0], [])[0]
    views, enc = study.observed(movie)
    actor0 = actor.Clock()
    out = study.windows(actor0,views,enc)
    assert out and not actor0.lessons
    v = deepcopy(views)
    end = out["later"]["at"]
    for d in v:
        if d["gate"]["read"] > end:
            d["face"] = d["ball"] = None
    q = [(t, a if t<=end else [100.]*3) for t,a in enc]
    assert study.windows(actor0,v,q) == out
    assert out["later"]["at"] - out["rise"]["at"] <= 2/30+1e-9
    with pytest.raises(ValueError):
        actor.centerline(views,enc[:2])


def test_counterfactual_clock_free_first_offer():
    data = json.loads(gzip.decompress(study.RESULT.read_bytes()))
    for r in data["fresh"]:
        if r["slot"]:
            continue
        for p in r["early"].values():
            assert p["offsets"]["prior"] == actor.PRIOR
            assert p["offsets"]["carry"] == p["offsets"]["current"]
            assert p["offsets"]["vertical"] == .040


def test_paired_development_coverage():
    d = json.loads(study.SUMMARY.read_bytes())
    assert d["holds"] == [190425,190425,190426,190426]
    assert d["fresh"]["all"]["later"]["offers"] == 40
    assert [x["index"] for x in d["desk"]] == list(range(51,59))


@pytest.mark.parametrize("fault", ("sample", "activation", "substitution", "demo"))
def test_reject_unavailable_inputs(fault):
    record = json.loads((study.ROOT/"example.json").read_bytes())
    if fault=="sample":
        record["samples"][0]["stamp"] = 1.e10
    elif fault=="activation":
        record["active"] = None
    elif fault=="substitution":
        record["substitutions"] = [record["exchanges"][0]]
    else:
        record["summary"]["demo"] = True
    with pytest.raises(ValueError):
        review.review(record)


def test_lesson_only_changes_the_following_forecast():
    from scripts.continual import shaft_clock_lesson as lesson
    forecast = {"40":.56, "current":.53}
    memory = []
    before = lesson.predict(forecast,memory)
    memory.append(.021)
    memory.append(.037)
    after = lesson.predict(forecast,memory)
    assert before["carry"] == .53
    assert after["carry"] == pytest.approx(.559)
    assert after["latest"] == pytest.approx(.567)
    assert after["frozen"] == pytest.approx(.551)
    assert after["reverse"] == pytest.approx(.501)
    assert lesson.observe([], forecast) is None


def test_lesson_reproduces_previous_grades_and_never_reads_hidden_labels():
    from scripts.continual import shaft_clock_lesson as lesson
    d = json.loads(gzip.decompress(study.RESULT.read_bytes()))["fresh"]
    changed = deepcopy(d)
    for r in changed:
        r["second"] += .06
    baseline = lesson.run(d,True)["records"]
    revised = lesson.run(changed,True)["records"]
    for p, q in zip(baseline, revised, strict=True):
        assert p["residual"] == q["residual"]
        assert q["error"]["carry"] == pytest.approx(p["error"]["carry"]-60.)
    for r in d:
        if r["forecast"]:
            reconstructed = lesson.predict(r["forecast"]["predicted"],[])
            assert "second" not in r["forecast"]["predicted"]
            assert reconstructed["current"] == r["forecast"]["predicted"]["current"]
    assert baseline == json.loads((study.ROOT/"lesson.json").read_text())["fresh"]["records"]
