import numpy as np
import pytest

from scripts.experimental import tt154_actuator_curriculum as t


def test_deep_plane_projects_both_components_at_same_depth():
    # With equal x/y drag, the horizontal line slope is unchanged.
    dt = .43 / (.98 * 4.)
    x, z = t.deep(dict(xyz=[.12, -1.10, .88], velocity=[-.20, -4., 1.]))
    assert x == pytest.approx(.12-.43*.05)
    assert z == pytest.approx(.88+dt-4.905*dt**2)
    with pytest.raises(ValueError):
        t.deep(dict(xyz=[.12, -1.10, .88], velocity=[-.20, 4., 1.]))


def test_signed_motor_exposure_uses_presolve_velocity_and_signed_cap():
    m = np.zeros((20, 43))
    m[:, 0] = (1+np.arange(len(m)))*.002
    m[:, 3:8] = [2, 1, -3, 1, -.2]
    m[:, 8:13] = [4, 5.4, -3, 1, -.2]
    m[:, 13:18] = [2, -3, -1., 0., 0.]
    m[:, 18:23] = [-3, -3, -2, -3, 0.]
    m[:, 23:28] = [2, 2, 3, 3, 0.]
    s = t.exposure(m, 0, .04)
    assert s['clipped_fraction'] == [1., 1., 0., 0., 0.]
    assert s['clipped_motoring_fraction'] == [1., 0., 0., 0., 0.]
    assert s['above_90pct_no_load_fraction'] == [0., 1., 0., 0., 0.]


def test_published_mechanical_receipts_have_the_same_real_incoming_and_verified_tail():
    docket = t._read(t.PLAN)
    data = t._read(t.OUT)
    assert data['complete'] and data['protocol_sha256'] == t._hash(t.PLAN)
    assert [r['case'] for r in data['rows']] == docket['cases']
    for r in data['rows']:
        a, b = r['stock'], r['assist']
        assert a['exact_stock'] and a['incoming'] == b['incoming']
        assert a['armed_at'] == b['armed_at']
        assert a['armed_substeps'] == 0 < b['armed_substeps']
        for x in (a, b):
            assert x['clearance']['samples'] > 0
            assert x['clearance']['penetration_samples'] == 0
        if r['case']['group'].startswith('low_'):
            (p,) = a['actual_plane']
            assert abs(p['p'][0]) < .1 and p['p'][1] == t.PLANE and p['p'][2] < 1.
            assert a['actual_plane'] == b['actual_plane']


def test_published_teacher_keeps_equal_opportunity_and_no_unsupported_promotion():
    from scripts.experimental import tt154_actuator_teacher as teacher

    docket, data = t._read(teacher.PLAN), t._read(teacher.OUT)
    assert data['complete'] and data['protocol_sha256'] == t._hash(teacher.PLAN)
    assert [r['case'] for r in data['rows']] == docket['cases']
    pack = t._read(t.ROOT/'source-tapes.json.gz')
    assert pack['source_sha256'] == t._read(t.PLAN)['source_sha256']
    for r in data['rows']:
        a, b = r['arms']['stock'], r['arms']['assist']
        assert len(a['played']) == len(b['played']) == (teacher.LIVE if r['opened'] else 0)
        assert sum(s['trials'] for s in a['simulation']) == sum(s['trials'] for s in b['simulation'])
        archived = next(x for x in pack['rows'] if x['case'] == r['case'])
        offer = archived['source_row']['placements']['delivered'][r['case']['leg']]
        for arm in (a, b):
            for trial in arm['played']:
                assert trial['clearance']['penetration_samples'] == 0
                assert t.digest_json(trial['placement']['far_contact']) == t.digest_json(offer['far_contact'])
                assert t.digest_json(trial['placement']['near_bounce']) == t.digest_json(offer['near_bounce'])
    assert data['open_annealing'] == (len(data['qualified_assist_only']) >= 2)
