from copy import deepcopy
import json

import numpy as np
import pytest

from scripts.continual import servo_review as review
from scripts.continual import servo_distribution as dist


def motion(offset=0):
    return [(33*i,[.1*(i+offset)]*3,[i*.05]*3) for i in range(12)]


def test_resumed_review_uses_same_model_and_uncertainty():
    d = review.restore(None)
    assert review.evaluate(d,motion())['assessed']==10
    state = json.loads(json.dumps(review.save(d)))
    restored = review.restore(state)
    assert review.evaluate(d,motion(2))==review.evaluate(restored,motion(2))
    assert review.save(d)==review.save(restored)
    with pytest.raises(ValueError,match='Duplicate'):
        review.evaluate(restored,motion())
    assert review.save(d)==review.save(restored)
    bad = deepcopy(state)
    bad['history'].pop()
    with pytest.raises(ValueError,match='Incomplete'):
        review.restore(bad)


def test_distribution_does_not_read_later_motion():
    x,y = dist.Distribution(),dist.Distribution()
    a = motion()
    b = motion()
    b[9] = (297,[0]*3,[0]*3)
    for first,second in zip(a[:9],b[:9],strict=True):
        left,right = x.tick(*first[1:]),y.tick(*second[1:])
        for key in left:
            np.testing.assert_array_equal(left[key],right[key])
    assert 'local' in left
    assert not np.array_equal(x.tick(*a[9][1:])['velocity'],y.tick(*b[9][1:])['velocity'])


def test_reject_bad_cadence_and_keep_original_state():
    d = review.restore(None)
    review.evaluate(d,motion())
    before = review.save(d)
    rows = motion(1)
    rows[4] = (112,*rows[4][1:])
    with pytest.raises(ValueError):
        review.evaluate(d,rows)
    assert review.save(d)==before


def test_missing_and_offset_limits():
    row = dict(active=1,home=[0.]*5,exchanges=[dict(sampled=1,ref=np.deg2rad([0,6,0,-1,0]).tolist())])
    assert review.headroom(row) is None
    row['limits'] = np.deg2rad([[-90.,90.],[-90.,90.],[-1.,45.],[-10.,45.],[-10.,10.]]).tolist()
    h = review.headroom(row)
    assert h['limited'] and h['inside']
    np.testing.assert_allclose(h['degrees'],[[14,2],[1,8],[7,9]])
    row['limits'][0] = [1.,-1.]
    with pytest.raises(ValueError):
        review.headroom(row)


def test_empirical_estimate_and_sign():
    prior = np.array([3.,-2.,0.])
    values = np.array([[-2.,4.,1.],[-2.,2.,1.],[0.,0.,0.]])
    y,lo,hi,risk = dist.describe(values,np.ones_like(values),prior)
    np.testing.assert_allclose(risk,[2/3,2/3,0])
    assert (lo<=y).all() and (hi>=y).all()
