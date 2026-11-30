"""Necessary reference bounds, signed-motion checks and held source separation."""

import numpy as np

from scripts.experimental import tt234_attainable_preparation as t


def test_signed_peak_analytic_limits():
    assert t.acceleration(0., 0., .4, 0., .2) == np.float64(39.99999999999999)
    np.testing.assert_allclose(t.acceleration(0., 0., .02, .2, .2), 1.)


def test_exact_reference_intersection_has_no_false_common_point():
    box=(np.array([[-.4, -.5], [.49,-.6]]), np.array([[.37,.4],[1., .3]]))
    r=t.intersect(box,np.zeros(2),24)
    assert not r["intersects"]
    assert r["binding"]==0
    np.testing.assert_allclose(r["min_slack_rad"],-.06)


def test_held_release_data_are_disjoint_and_question_rejected():
    _, training,a=t.rows("train")
    _, held,b=t.rows("exam")
    assert not training & held and 12968 not in training | held
    out=t._read(t.OUTPUT)
    assert out["protocol"]==t._hash(t.PLAN)
    assert a["gated"]==318 and b["gated"]==193
    assert not out["held_gate_pass"]
    p=out["distribution"]["diagnostic_tradeoff"]
    assert sum(q[0] for q in p["straight_extension"][-1]["held"].values())==169
    assert len(p["irreconcilable_one_by_one"]["held"])==2
    assert not p["extra_teacher_post_cue_controls"]["2"]["held"]["intersects"]
    assert p["extra_teacher_post_cue_controls"]["3"]["held"]["intersects"]
