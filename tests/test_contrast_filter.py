import numpy as np
import pytest

from scripts.continual import contrast_filter as actor, contrast_filter_score as study


def test_discriminant_is_fitted_from_matched_pairs():
    pairs = [[[i,a],[i+.1,a]] for i,a in ((.59,1.),(.62,2.),(.65,3.))]
    model = actor.train([*pairs,[None,[.1,.2]]],2)
    assert model["count"]==3
    for x,y in pairs:
        assert actor.evidence(model,x)<actor.evidence(model,y)
    assert actor.evidence(model,None)==0
    with pytest.raises(ValueError):
        actor.evidence(model,[.71,np.nan])


def test_missing_evidence_decays_without_inverting():
    f = actor.Filter()
    assert f.predict()==.5
    f.update(3.)
    a = f.predict()
    assert .5 < f.update(0.) == a < .8
    assert f.update(-3.)<.5


def test_optics_can_ignore_extra_fields():
    import json
    with open("artifacts/cl1919_gap_evidence/example.json") as f:
        record = json.load(f)
    from scripts.continual import shaft_clock_review as ready
    frames,_ = ready.inputs(record)
    a = actor.observe(frames)
    assert a and len(a)==6
    assert a==actor.observe([dict(t,law=9.2,contact=True) for t in frames])
    assert actor.observe([]) is None


def test_actions_precede_evidence_and_use_only_the_selected_history():
    model = dict(center=[0.],weights=[3.])
    log = []
    def signature(row,k):
        log.append((row["i"],k))
        return [1.-2*k]
    rows = [dict(i=i,rehearsal=dict(n=2,floor=1),mixed=dict(n=1,floor=1)) for i in range(4)]
    trace = study.run(rows,"context",signature,{"context":model})
    assert [t["j"] for t in trace]==[0,1,0,1]
    assert log==[(i,t["j"]) for i,t in enumerate(trace)]


def test_learned_only_on_prior_panel():
    data = study.load(study.RESULT)
    for name,n in (("context",6),("raw",1)):
        assert data["models"][name]==actor.train(data["practice"],n)
    assert data["report"]["speed"]["context"]["reach"][0]==24
