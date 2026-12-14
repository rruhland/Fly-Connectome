import numpy as np
from scripts.continual import first_contact as study


def test_material_velocity_uses_rotation_at_top_surface():
    n = np.array([0., 0., 1.])
    twist = np.array([1., 0., 0., 0., 0., -.1])
    np.testing.assert_allclose(study.material_velocity(n, np.array([0., .02, .026]), twist),
                               [0., -.006, -.08])


def test_first_contact_receipts():
    report = study.report()
    assert report == study.read(study.ROOT/'results.json')
    assert report['timing_material'] and not report['optical_material']
    for p in report['rows'].values():
        assert all(r['clearance_mm'] > 0 for r in p.values())
        assert p['table']['first_rise_mm'] == p['frozen']['first_rise_mm']
    native = report['rows']['native']['table']
    assert native['requested'] < 0 < native['achieved']
