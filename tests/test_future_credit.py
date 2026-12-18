import numpy as np
from scripts.continual import future_credit_score as study


def test_held_launch_has_no_effect_on_its_predictions():
    x = np.random.default_rng(32).normal(size=(8,6))
    ids = np.repeat(np.arange(4),2)
    sign = np.tile([-1.,1.],4)
    scores = np.array([3,1,0,2,1,1,0,0])
    other = scores[::-1]
    for shuffle in (False,True):
        pred = study.choose(x,ids,sign,scores,other,shuffle=shuffle)
        changed = scores.copy()
        changed[:2] = 0
        after = study.choose(x,ids,sign,changed,other,shuffle=shuffle)
        np.testing.assert_array_equal(pred[:2],after[:2])
        assert np.any(pred[2:]!=after[2:])


def test_change_after_second_success_does_not_drive_choice():
    x = np.ones((6,6))
    ids = np.arange(6)
    sign = np.ones(6)
    a = np.array([1,0,1,0,1,0])
    b = np.full(6,2)
    np.testing.assert_allclose(study.choose(x,ids,sign,a,b),study.choose(x,ids,sign,a,100*b))


def test_displaced_second_is_distinct_from_first():
    result = study.summary(np.array([0,1,2,3]),np.array([2,3,0,1]))
    assert result['saved']==result['lost']==[1,2]
    assert result['score']==5 and result['halves']==[0,2]
