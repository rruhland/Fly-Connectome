import json
import numpy as np
from scripts.continual import ball_drift as d


def test_relative_motion_uses_rotation_and_removes_normal_component():
    a = np.zeros((2, 19))
    a[:, 8] = -1
    a[:, 18] = 1
    m = np.zeros((2, 15))
    m[:, :3] = [.03, .02, 0.]
    m[:, 9:12] = [0., 0., 10.]
    m[:, 12:15] = [1., 2., 3.]
    m[:, 3:6] = m[:, 12:15]+np.cross(m[:, 9:12], m[:, :3])+[0., -4., 0.]
    m[1, 3:6] += [3., 0., -4.]
    x, face = d.geometry(a, m)
    assert face.all()
    np.testing.assert_allclose(x, [[.03, 4., 0., 0.], [.03, 4., 0., 5.]], atol=1e-12)


def test_arrivals_have_equal_weight_and_mixed_only_for_rank():
    cases = [dict(x=np.ones((n, 4)), y=np.full(n, b)) for n, b in [(13, True), (1, False)]]
    model = d.fit(cases, 4)
    np.testing.assert_allclose(d.predict(model, cases[0]['x']), .5)
    assert d.ranking(np.arange(13), cases[0]['y']) is None
    assert d.ranking(np.array([1, 1, 0]), np.array([True, False, False])) == .75


def test_drift_receipts_and_disjoint_launches():
    result = d.report()
    assert result == json.loads((d.ROOT/'results.json').read_text())
    assert result['groups']['later']['conflicts'] == 0
    assert result['groups']['later']['mixed'] == 13
    launches = [{r['launch'] for r in result['rows'] if r['panel'] == panel}
                for panel in d.c.source.PANELS]
    assert sum(map(len, launches)) == len(set.union(*launches))
