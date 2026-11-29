import pytest

from scripts.experimental import tt161_reference_headroom as t


def test_normalized_limit_is_not_a_measured_speed():
    doc = t.t._read(t.PLAN)
    assert doc['same_five_axis_rated_slew_rad_s'] == pytest.approx(4.16)
    assert doc['normalization_base_rad_s'] == pytest.approx(5.2)
    assert doc['manufacturer_no_load_rad_s'] == pytest.approx(5.4541539)


def test_all_archived_stock_controls_match_their_physical_windows():
    doc = t.t._read(t.OUT)
    pack = t.t._read(t.PACK)
    assert doc['protocol'] == t.t._hash(t.PLAN)
    assert [r['case'] for r in doc['rows']] == [r['case'] for r in pack['rows']]
    for r in doc['rows']:
        assert r['first_move_tick'] <= r['first_cap_tick']
        for w in (r['early'], r['final']):
            assert w['active_axis_samples'] >= w['active_at_torque_cap_samples']
            assert w['active_at_torque_cap_samples'] == (w['active_at_motoring_cap_samples']
                                                        + w['active_braking_at_torque_cap_samples'])


def test_public_time_is_compared_to_the_exact_first_motion_clock():
    optical = t.t._read(t.OPTICAL)
    assert optical['complete']
    assert optical['protocol'] == t.t._hash(t.PLAN)
    assert [r['release'] for r in optical['rows']] == list(t.FIXED)
    for r in optical['rows']:
        assert r['first_fresh'] == next((v['tick'] for v in r['observations'] if v['fresh']), None)
        assert all(v['tick'] >= r['armed'] for v in r['observations'])
        assert r['first_strict_native_error'] == next((v['tick'] for v in r['observations']
            if v['fresh'] and v['position_error']<.025 and v['velocity_error']<.50),None)
