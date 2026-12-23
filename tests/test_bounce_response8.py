import numpy as np
import pytest

from scripts.continual.bounce_response8 import update


def stroke(demand,travel):
    # Both reference and resting encoder include arbitrary offsets and sag.
    ref = np.deg2rad([0.,9.,8.,7.,0.,0.])
    q = ref-.03
    split = np.deg2rad([0.,.2,.3,.5,0.,0.])
    rows = [dict(ref=ref,issued=ref-demand*split,wrote=True,q=q,sampled=i/30)
            for i in range(4)]
    rows[-1]["q"] = q-travel*split
    return rows


def test_pitch_weight_tracks_response_ratio_not_size_of_the_move():
    # Formerly 1.6 degrees cancelled the following opening while .6
    # degrees restored it, despite these being the exact same response.
    weight = 0.
    for _ in range(12):
        big = update(weight,stroke(4.,1.6),0.)
        small = update(weight,stroke(1.5,.6),0.)
        assert big==pytest.approx(small)
        assert weight<big<.15
        weight = big
    assert weight>.14


def test_one_outlier_cannot_cancel_an_opening_but_persistent_feedback_counts():
    weight = update(0.,stroke(3.,3.),0.)
    assert weight==.125
    for _ in range(25):
        weight = update(weight,stroke(3.,2.7),0.)
    assert .49<weight<=.5
    assert update(weight,stroke(3.,0.),0.)==pytest.approx(.75*weight)
    assert update(1.,stroke(3.,3.),0.)==.5
    for invalid in (np.nan,-.1,1.1):
        with pytest.raises(ValueError):
            update(invalid,[],None)


def test_no_credit_for_missing_delayed_downward_or_interrupted_opening():
    prior = .2
    rows = stroke(4.,2.)
    assert update(prior,rows,None)==prior
    assert update(prior,rows[:-1],0.)==prior
    assert update(prior,rows[1:],0.)==prior
    assert update(prior,stroke(-4.,-2.),0.)==prior
    assert update(prior,stroke(.5,.1),0.)==prior
    assert update(prior,[dict(rows[0],wrote=False),*rows[1:]],0.)==prior
    assert update(prior,rows+[dict(rows[-1],verified_gap=True)],0.)>prior
    assert update(prior,[dict(rows[0],sampled=-1.),*rows],0.)>prior
    assert update(prior,[*rows[:-1],dict(rows[-1],sampled=.125)],0.)==prior
    rows[2]["verified_gap"] = True
    assert update(prior,rows,0.)==prior
