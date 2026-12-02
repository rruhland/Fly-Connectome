import numpy as np

from scripts.experimental import tt280_short_low_audit as audit, tt280_low_pulse as policy
from scripts.experimental import tt280_low_correction as lesson
from scripts.experimental.tt4_transfer_trial import _read


def test_finite_disk_clearance_has_separate_axial_and_rim_contributions():
    n = np.array([0., 1., 0.])
    assert np.isclose(audit.gap(np.array([0., .024, 0.]), n)['disk_gap_m'], -.002)
    assert np.isclose(audit.gap(np.array([.107, 0., 0.]), n)['disk_gap_m'], .011)
    assert audit.gap(np.array([.096, .026, 0.]), n)['disk_gap_m'] > 0.


def test_timing_confirmed_archive_keeps_actual_touch_fault_separate():
    def records(bank):
        yield from ((r['card']['id'], a) for r in _read(audit.ROOT / (bank+'-low.json.gz'))['rows']
                    for a in r['arrivals'])
    before = list(records('before'))
    after = list(records('after'))
    assert len(before) == 8 and len(after) == 6
    bad_touches = [(i, a['leg']) for i, a in before+after if a['touched'] and not a['paid']]
    assert bad_touches == [(4802, 3)]
    assert sum(r['paid'] for _, r in before+after) == 4


def test_public_paid_template_is_learned_from_executed_rgb_and_encoder_pose():
    d=_read(audit.ROOT/'donor-9550-public.json.gz')
    got=lesson.template(d)
    assert -.071 < got['learned_dz_m'] < -.064
    assert 3.7 < got['optical']['outbound'][1] < 3.9
    assert got['optical']['time_s'] < got['optical']['available_s']


def test_polarities_match_at_common_rate_headroom_and_never_change_gripper():
    origin=np.array([.77, -.80, -.20, .64, .02, .09])
    v=np.array([-.18, -.19, .15, .42, -.15])
    a=policy.pulse(origin,v,+1,3)
    b=policy.pulse(origin,v,-1,3)
    np.testing.assert_allclose(a+b,2*origin,atol=2e-16)
    assert a[-1]==b[-1]==origin[-1]
    assert np.max(abs(a[:5]))<=.8 and np.max(abs(b[:5]))<=.8


def test_changed_exact_arrival_did_not_convert_and_paid_control_is_unchanged():
    r=_read(policy.RESULTS)
    assert r['held'] is None
    for row in (r['learned'],r['negative']):
        assert row['matched'] and not row['touched'] and not row['paid']
        assert row['first_change']==78 and row['actual_changed_ticks']==9
    x=_read(audit.ROOT/'pulse-proof.json')['proofs']
    assert all(p['proof']['clearance']['penetration_samples']==0 for p in x)
    assert 0 < x[0]['received_geometry']['closest_changed']['disk_gap_m'] < .007
    assert x[-1]['exact_stock_actions'] and x[-1]['exact_stock_events']
