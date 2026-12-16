import numpy as np
from scripts.continual import opponent_pixels as eye,opponent_pixels_score as score


def test_visible_stereo_and_missing_eye():
    image = np.zeros((288,384,3),np.uint8)
    image[80:87,140:149] = [55,58,63]
    pts = eye.mask(image)
    np.testing.assert_array_equal(eye.moments(pts)[:3],[144.,83.,63.])
    assert eye.features([[pts,pts]]*2+[[pts,[]]]) is None


def test_no_learning_from_same_start_or_future_labels():
    rows = [dict(launch=i,ball=np.array([i]),combined=np.array([i]),crop=None,target=np.array([i,1.]))
            for i in (0,1,2,2,3)]
    first = score.forecasts(rows,3)
    for r in rows[2:]:
        r['target'][:] = 20.
    second = score.forecasts(rows,3)
    for k,v in first.items():
        np.testing.assert_array_equal(v,second[k])


def test_reissue_paddle_observer():
    assert score.report()==score._read(score.ROOT/'results.json')
