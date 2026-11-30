from scripts.experimental import tt227_natural_low_audit as audit
from scripts.experimental.tt4_transfer_trial import _read, _hash


def test_mixed_clock_moves_only_paid_low_center_to_wing():
    seal = _read(audit.PLAN)
    assert _hash(audit.INPUT) == seal['source']
    counts, cases = audit.coverage(_read(audit.INPUT)['rows'])
    assert counts == seal['coverage']
    assert counts['mixed_upstream_and_deep']['center_low_paid'] == 1
    assert counts['same_deep']['center_low_paid'] == 0
    assert counts['same_deep']['wing_low_paid'] == 19
    assert len(cases) == 1
    assert cases[0]['index'] == 26
    assert cases[0]['physical_class_projection'] == 'wing_low'


def test_signed_face_reply_and_full_clearance_are_bound():
    point = _read(audit.NATIVE)
    assert point['protocol'] == _hash(audit.PLAN)
    assert point['camera'] == _hash(audit.PUBLIC)
    assert point['card']['id'] == 4317
    x,y,z = point['actual_incoming_deep']['position']
    assert audit.classes.category(x,z) == 'wing_low'
    assert abs(y-audit.PLANE) < 1e-12
    assert point['actual_incoming_deep']['time'] < point['original_offer']['near_contact']['time']
    hit = point['near_first_solver_contact']
    assert 0 < hit['face_radius_m']-hit['radial_m'] < 0.0001
    assert hit['signed_alignment'] < -.99
    assert point['actual_next_far_answer']['kind'] == 'legal_return'
    assert point['actual_next_far_answer']['side'] == -1
    assert point['matched_camera_issued_count'] == point['actual_next_far_answer']['step']
    assert point['launches'] == 1
    assert (point['owned'],point['far']) == (24,25)
    assert point['normal_cad']['penetration_samples'] == 0
    assert point['normal_cad']['samples'] == 19449
