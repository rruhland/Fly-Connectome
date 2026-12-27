"""Public prefixes, cross-fit separation, matched commands and saved outcomes."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import reversal_margin as model
from scripts.continual import reversal_margin_replay as run
from scripts.continual import reversal_margin_score as score
from scripts.continual import reversal_margin_review as review


def sample():
    return dict(horizon=1.,ratio=.6,incoming=-1.,body=.6,q=[1.,1.,1.],previous=[0.,0.,0.],issued=[2.,2.,2.])


def test_physical_prior_and_evidence_limits():
    f = model.feature(6,**sample())
    assert f["nominal"] == pytest.approx(1000*(.6+1.6*.17)**2/19.62)
    assert np.all(abs(f["x"])<=3)
    with pytest.raises(ValueError):
        model.feature(4,**sample())
    with pytest.raises(ValueError):
        model.feature(7,**dict(sample(),q=[1,2]))
    with pytest.raises(ValueError):
        model.feature(7,**dict(sample(),ratio=np.inf))
    assert [model.strength(k) for k in (30,50,59,68,80)] == [0,0,.5,1,1]


def test_first_trigger_has_no_access_to_future():
    def prefix():
        for i in range(8):
            yield dict(choice=dict(originalH=9-i,ratio=.63),effect=dict(n=int(i>=5),request=dict(incoming=-1.12)),
                       rateReadout=dict(body=[.55,.64,.76]),encoder=[1,2,3],issued=[0,1,2,3,0])
        raise AssertionError("Future data requested")
    f = model.first(prefix())
    assert f["index"] == 7
    assert model.first([]) is None


def test_zero_coverage_missing_values_and_clipped_updates():
    f = model.feature(6,**sample())
    empty = model.fit([(None,50),(f,None)])
    y = model.predict(empty,f)
    assert empty["n"]==0 and y["prior"]==y["nominal"]
    assert model.predict(empty,None) is None
    a = model.fit([(f,120.)])
    b = model.fit([(f,1200.)])
    np.testing.assert_array_equal(a["coef"],b["coef"])
    assert 0 < model.predict(a,f)["prior"]-f["nominal"] < 120-f["nominal"]
    with pytest.raises(ValueError):
        model.fit([(f,-2.)])


def test_each_history_excluded_at_every_height():
    saved = run.earlier.read(run.DATA)
    records = [r for name in run.TRAIN for r in saved["rows"][name]]
    for g, recalled in enumerate(saved["memory"]):
        model_fit = run.prior(records,g)
        np.testing.assert_allclose(model_fit["coef"], recalled["coef"],rtol=0,atol=1.e-11)
        assert model_fit["donors"] == recalled["donors"]
        assert all(name in run.TRAIN and i//4 != g for name,i in recalled["donors"])
    for items in saved["rows"].values():
        for row in items:
            if row["cue"] is not None:
                k=min(6,row["history"])
                p=model.predict(saved["memory"][k],row["cue"])
                assert p["prior"]==pytest.approx(row["forecast"]["prior"])
                assert p["scale"]["opposite"]+p["scale"]["prior"]==pytest.approx(1)
                assert p["scale"]["gentle"]==.5*p["scale"]["prior"]


def test_no_change_before_current_cue_and_no_untriggered_command():
    saved=run.earlier.read(run.DATA)
    for items in saved["rows"].values():
        for row in items:
            for key in model.ROLES:
                part = row[key]
                if not row["cue"] or not row["forecast"]["scale"][key]:
                    assert row["base"]["pitch"]==part["pitch"]
                else:
                    end=row["start"]+row["cue"]["index"]
                    assert row["base"]["pitch"][:end]==part["pitch"][:end]
                assert part["n"]==part["shifts"][6] and part["floor"]==min(part["shifts"])


def test_preserved_prior_study_and_all_hold_controls():
    saved=run.earlier.read(run.DATA)
    before=run.earlier.read(run.earlier.DATA)
    assert sum(len(x) for x in saved["holds"].values())==18
    for name in (*run.TRAIN,"varied"):
        for row, ref in zip(saved["rows"][name],before["rows"][name],strict=True):
            assert row["seed"]==ref["seed"]
            assert row["full"]["pitch"]==ref["camera"]["pitch"]
            assert row["base"]["shifts"]==ref["base"]["shifts"]


def test_saved_summaries_and_mechanical_control():
    saved=run.earlier.read(run.DATA)
    for p,h in saved["pins"].items():
        assert sha256(Path(p).read_bytes()).hexdigest() == h
    result=score.summarize(saved)
    assert json.loads(score.SUMMARY.read_bytes())==result
    assert review.review(saved)==json.loads(review.RESULT.read_bytes())
    assert result["recovered"]["error"]["offers"]==8
    assert result["panels"]["aim"]["prior"]["difference"]["displaced"]==[1,0,0]
    assert result["panels"]["aim"]["nominal"]["n"]==result["panels"]["aim"]["prior"]["n"]==17
    assert not result["checks"]["advance"]
