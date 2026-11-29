"""Offline schedule and genuine shared-arrival conventions for TT155."""

from scripts.experimental.tt155_camera_duty_confirmation import PLAN, first_offer
from scripts.experimental.tt4_transfer_trial import _read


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
