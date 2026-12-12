import numpy as np

from scripts.experimental import tt1375_rim_audit as audit


def test_static_projection_uses_requested_orientation_and_same_approach():
    arm = audit.rotary.Arm()
    c = dict(time=1., ball=[-.32, -1.51, .99], velocity=[0., -3., .8], incoming=[0., -4.5, .6])
    for pair in (audit.STOP, [-1.71, -1.45]):
        result = audit.static(arm, c, -.32, 30, pair)
        pos, normal = audit.frame(arm, result['q'])
        np.testing.assert_allclose(normal[0], [0, np.sqrt(.75), .5], atol=1.e-8)
        delta = audit.incoming(c, 1-1/480+result['shift_ms']/1000) - pos[0]
        np.testing.assert_allclose(delta @ normal[0], .026)
        np.testing.assert_allclose(np.linalg.norm(delta-.026*normal[0])*1000, result['radius_mm'])


def test_report_matches_archived_inputs_and_edge_evidence():
    out = audit._read(audit.ROOT / 'summary.json')
    assert all(audit._hash(audit.Path(k)) == h for k, h in out['pins'].items())
    assert out['stats']['within_60_mm']['stops']['30'] == 12
    assert out['stats']['max_interior_gap_deg'] < 4.
    assert sum(r['tilt_range_deg'][0]-r['velocity_change_deg'] > 17
               and min(r['first_radius_mm'].values()) > 80 for r in out['matched']) == 3
