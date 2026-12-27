from hashlib import sha256

import numpy as np
import pytest

from scripts.continual import setup_generalization as actor
from scripts.continual import setup_generalization_score as study


def test_mixture_agrees_with_stationary_ridge_when_hazard_is_zero():
    values = [200., 150., -120.]
    m, v = actor.mixture(values, hazard=0.)
    expected = 1./(1./actor.PRIOR**2+len(values)/actor.SIGMA**2)
    np.testing.assert_allclose([m, v], [sum(values)*expected/actor.SIGMA**2, expected])
    assert actor.mixture(values, hazard=1.)[0] == pytest.approx(actor.mixture(values[-1:])[0])


def test_invisible_switch_requires_a_lesson():
    values = [160., 180.]
    assert actor.mixture(values)[0] > 0
    assert actor.mixture(values+[-180.])[0] < 0 < actor.mixture(values+[-180.], hazard=0.)[0]
    assert actor.mixture([800., *values*4]) == actor.mixture(values*4)
    with pytest.raises(ValueError):
        actor.mixture([float("inf")])


def test_only_activation_prefix_and_signed_measured_translation():
    points = [(-20., -60., 0.), (0., -10., .25)]
    assert actor.descent(points) == (5., 45.)
    assert actor.descent(points+[(30., 25., -9.)]) == (5., 45.)
    assert actor.descent([(-100., -120., 0.), points[1]]) == (5., 0.)
    enc = [(0., [0.,0.,0.]), (50.,[1.,0.,0.])]
    v = actor.velocity((40.,0.),(90.,0.),100.,enc)
    assert 79 < v < 80
    assert actor.velocity((40.,0.),(90.,0.),100.,enc+[(101.,[10.,0.,0.])]) == v
    assert actor.velocity((40.,0.),(100.,0.),100.,enc+[(101.,[10.,0.,0.])]) is None
    with pytest.raises(ValueError):
        actor.velocity((40.,0.),(90.,0.),89.,enc)


def test_different_ready_senses_and_wrong_retrieval():
    key = actor.Key((0.,)*6, (0.,)*3)
    other_arm = actor.Key(key.wrist, (.2,0.,0.))
    other_camera = actor.Key((1.,)*6, key.response)
    memory = actor.Memory()
    first = memory.predict(key, [])
    memory.learn(key, first, None)
    assert memory.predict(key, []) == first
    memory.learn(key, first, -130.)
    second = memory.predict(other_arm, [])
    assert second["speed"]["wrist"] < 0 == second["speed"]["carry"]
    assert memory.predict(other_camera, [])["speed"]["body"] < 0
    memory.learn(other_arm, second, 220.)
    restored = memory.predict(key, [])["speed"]
    assert restored["carry"] < 0 < restored["wrong"]
    assert restored["reverse"] == -restored["carry"]
    assert restored["latest"] == 220.
    assert actor.Key().match(key) == (False,False)


def test_learning_does_not_edit_the_existing_request_or_timing_limits():
    x = np.ones((12,35))
    w = np.ones((3,6))
    m, k = actor.Memory(), actor.Key()
    d = m.predict(k, [(0., -10., 0.)])
    m.learn(k, d, 170.)
    assert d["speed"]["carry"] == 0
    z = actor.requests(x,w,m.predict(k,[(0.,-10.,0.)]))
    np.testing.assert_array_equal(z[0], x)
    assert (z[:,:,:2] == x[:,:2]).all() and (z[:,7:] == x[7:]).all()
    assert z[1,0,2] > 1 > z[actor.ACTORS.index("reverse"),0,2]
    assert (actor.requests(x,w,None) == x).all()


def test_visible_and_hidden_roster():
    p = study.panel
    assert sha256(p.PLAN.read_bytes()).hexdigest() == p.LOCK
    assert len({p.path(i) for i in range(38)}) == 38
    for j in range(0,36,6):
        base = p.profile(j)
        assert base[2:] == p.profile(j+4)[2:]
        assert (base[2:] != p.profile(j+2)[2:]) == (j < 24)
        assert p.launch(j)[1][0]*p.launch(j+2)[1][0] < 0
        assert p.launch(j)[1][0]*p.launch(j+5)[1][0] > 0


def test_desk_targets_reproduce_prior_encoder_projection():
    prior = study.pair.read(study.ROOT.parent/"cl1886_face_travel/results.json.gz")["groups"]["desk"]
    for age in (10, 40, 70):
        rows = study.desk({},age)
        assert rows[1]["target"] is None
        assert rows[2]["forecast"]["lessons"] == 1
        for row, old in zip(rows, prior, strict=True):
            v = old["measurement"]
            if v:
                expected = 20000.*(v["drift"]+v["arm"][str(age)])/(v["second"]-v["first"])
                assert row["target"] == pytest.approx(expected)
                assert row["outcome_read"] > row["confirmed"]


def test_predictions_unchanged_after_erasing_future_and_nonpublic_fields():
    d = study.pair.read(study.RESULT)
    constants = study.table_observer.learned()
    scales = np.array(study.json.loads(study.SCALE.read_bytes())["models"][-1]["scale"])
    for i, r in enumerate(d["groups"]["visible"]+d["groups"]["hidden"]):
        if i%6 == 0:
            m = actor.Memory()
        if not r["active"]:
            assert not r["forecast"]
            continue
        film, = study.pair.read(study.panel.path(i))
        public = {k:film[k] for k in ("idle","prefix","x","local_body")}
        key, _ = study.ready(public, constants, scales)
        start = next(v["gate"]["read"] for v in film["detections"] if v["gate"]["verified"])
        available = [v for v in film["detections"] if v["gate"]["read"] <= start]
        pred = m.predict(key, study.activation(available, start))
        assert pred == r["forecast"]
        m.learn(key,pred,r["target"])


def test_retained_pairs_and_clocks():
    d = study.pair.read(study.RESULT)
    assert [v["seed"] for v in d["actions"]]+d["holds"] == list(range(188901,188939))
    for k, count in (("natural",19), ("visible",23), ("hidden",10)):
        s = d["predictions"][k]
        assert s["all"]["n"] == count and s["timing"]["outlier"] == s["timing"]["absent"] == 0
    assert d["predictions"]["visible"]["passed"]
    assert not any(d["predictions"][k]["passed"] for k in ("natural","hidden"))


def test_actuation_credit_and_timing_displacement():
    d = study.pair.read(study.RESULT)
    s = d["motor"]["all"]
    assert s["carry"]["n"] == s["base"]["n"] == 13
    assert s["carry"]["early_measured"] == 30 and s["body"]["changed_vs_full"] == 0
    assert s["reset"]["activation_vs_full"] == s["no_fall"]["activation_vs_full"] == 1
    assert not s["pooled"]["activation_vs_full"]
    assert s["carry"]["reach"][1] == 0
    assert sum(r["base"]["floor"] > r["carry"]["floor"] for r in d["actions"]) == 1
    assert sum(r["base"]["floor"] < r["carry"]["floor"] for r in d["actions"]) == 1


def test_posthoc_controls_only_use_finished_lessons():
    from scripts.continual import setup_generalization_audit as audit
    cue = np.arange(3),np.zeros(3),(.4,.6,.4)
    recent = np.arange(3),np.ones(3)*audit.COUNT,(.4,.5,.4)
    assert set(audit.retrieve(cue,[]).values()) == {0.}
    result = audit.retrieve(cue,[(cue,-120.),(recent,70.)])
    assert result["exact"] == result["nearest"] == -120.
    assert result["one_count"] == result["latest_match"] == 70.
    a = study.json.loads((study.ROOT/"audit.json").read_bytes())
    assert a["authority"]["n"] == 34 and a["authority"]["improved"] == 22
    assert a["groups"]["visible"]["optical"]["support"]["exact"] == 9
