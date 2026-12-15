import numpy as np
from scripts.continual import self_view as s


def test_rotation_covariance_and_missing_tool():
    with np.load(s.DATA) as d:
        rgb = d['original'][0]
    a = s.orientation(rgb)
    np.testing.assert_allclose(a.T@a,np.eye(3),atol=1e-10)
    np.testing.assert_allclose(np.linalg.det(a),1.,atol=1e-10)
    np.testing.assert_allclose(s.project(3*a),a,atol=1e-10)
    missing = np.zeros_like(rgb)
    assert s.orientation(missing) is None
    r = list(s.estimates(a,[missing,rgb,missing]))
    assert [v[1] for v in r]==[0,1,1]
    np.testing.assert_array_equal(r[1][0],r[2][0])


def test_rgb_only_prefix_reproduction():
    with np.load(s.DATA) as d:
        assert d['shifted'].shape==(4,8,288,384,3)
        template = s.reference(d['original'])
        for frames in d['shifted']:
            run = list(s.estimates(template,frames))
            for i in range(1,9):
                short = list(s.estimates(template,frames[:i]))
                np.testing.assert_allclose(short[-1][0],run[i-1][0],atol=1e-12)
    assert s.report()==s.read(s.ROOT/'results.json')
