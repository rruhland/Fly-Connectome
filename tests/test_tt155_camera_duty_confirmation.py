"""Offline schedule and genuine shared-arrival conventions for TT155."""

from scripts.experimental.tt155_camera_duty_confirmation import PLAN, ROOT, first_offer
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_assignment_is_release_disjoint_and_not_control_score_ranked():
    d = _read(PLAN)
    seen = {x for v in d['excluded'].values() for x in v}
    slots, ids = [], []
    for b in d['blocks']:
        for q in b['cards']:
            slots.append(q['control_slot'])
            ids.append(q['card']['id'])
            assert q['card']['id'] not in seen
        assert len(b['cards']) == 8
        assert b['stronger_control_returns'] == max(b['control_returns'].values())
    assert len(set(ids)) == len(ids) == 16
    assert slots == [8,10,11,12,14,16,17,19,20,21,22,23,24,25,26,27]
    assert [b['stronger_control_returns'] for b in d['blocks']] == [41,32]


def fixture(*, paid=False, far=None, bounce=None, lane=None):
    return dict(placements=dict(delivered=[dict(
        far_contact=far or {'time': 1.}, near_bounce=bounce or {'time': 1.2},
        target=[0., -1.30, 1.08, 3.5], near_landed=paid,
        near_contact={'time':1.50} if paid else None, receive_line=lane,
    )]))


def test_shared_arrival_cannot_be_counted_if_random_reply_has_changed():
    old = fixture(lane={'xyz':[0., -1.5, 1.07]})
    y = fixture(paid=True, lane={'xyz':[0., -1.5, 1.07]})
    z = first_offer(y, old, 80, 'ordinary')
    assert z['matched'] and z['new_paid'] and not z['old_paid']
    assert not first_offer(y, old, 59, 'ordinary')['matched']
    assert not first_offer(fixture(paid=True,bounce=dict(time=1.225)), old, 80, 'ordinary')['matched']
    assert not first_offer(fixture(paid=True,lane={'xyz':[.01,-1.5,1.07]}), old, 80, 'ordinary')['matched']


def test_first_native_block_is_an_immutable_pass_not_an_opening_rescue():
    path = ROOT / 'block1.json.gz'
    a = _read(path)
    m = _read(ROOT / 'block1-comparison.json')
    assert a['protocol'] == m['protocol'] == _hash(PLAN)
    assert m['actual'] == _hash(path)
    assert m['block_1_advances'] and len(a['rows']) == 8
    assert all(r['complete_natural'] for r in a['rows'])
    b = m['blocks'][0]
    assert b['conditions']['duty']['returns'] == [0,2,9,14,0,6,4,14]
    assert [b['conditions'][name]['learner_returns'] for name in ('ordinary','dense','duty')] == [41,33,49]
    assert b['contrasts']['ordinary']['shared_first_offer_counts'] == {'1_to_0':1, '1_to_1':6, 'unshared_or_undelivered':1}
    assert b['contrasts']['dense']['shared_first_offer_counts'] == {'0_to_0':1, '1_to_1':6, 'unshared_or_undelivered':1}


def test_both_independent_blocks_pass_without_a_shared_opening_rescue():
    file = ROOT / 'duty.json.gz'
    data = _read(file)
    report = _read(ROOT / 'comparison.json')
    assert report['actual'] == _hash(file) and report['complete'] and data['complete']
    assert data['rows'][:8] == _read(ROOT / 'block1.json.gz')['rows']
    assert len(data['rows']) == 16
    assert all(r['complete_natural'] for r in data['rows'])
    assert [b['conditions']['duty']['learner_returns'] for b in report['blocks']] == [49,43]
    assert max(r['score']['learner'] for r in data['rows']) == 21
    assert all(not b['contrasts'][k]['shared_first_offer_counts'].get('0_to_1')
               for b in report['blocks'] for k in ('ordinary','dense'))


def test_frozen_warning_would_not_enable_any_of_the_gained_command_forks():
    a = _read(ROOT / 'selective-camera-screen.json')
    assert a['files'][str(ROOT/'duty.json.gz')] == _hash(ROOT/'duty.json.gz')
    assert a['counts']['strict_shared_control_fork_gains'] == 5
    assert a['counts']['gains_alert_before_fork'] == a['counts']['gains_inbound_preserved_dense_packet'] == 0
    assert a['counts']['gains_inbound_before_fork'] == 5
    assert not any(r['train_release'] or r['warning_exam_release'] for r in a['rows'])


def test_independent_longest_point_has_native_cad_and_referee_replay():
    a = _read(ROOT / 'record.json')
    assert a['source_sha256'] == _hash(ROOT / 'duty.json.gz')
    assert a['tape_sha256'] == _hash(ROOT / 'record-tape.json.gz')
    assert a['card']['id'] == 12866 and a['own'] == 21 and a['launches'] == 1
    assert a['issued_controls'] == 2087 and a['exact_random_draws'] == 22
    assert a['clearance']['samples'] == 16689 and a['clearance']['penetration_samples'] == 0
