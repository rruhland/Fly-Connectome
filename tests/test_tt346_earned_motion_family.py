from scripts.experimental import tt346_earned_motion_family as s
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_exact_earned_reference_physically_succeeds_despite_nominal_false_negative():
    p=s.seal();d=_read(s.RESULT)
    assert d['complete'] and d['protocol']==_hash(s.PLAN)
    assert len({v['id'] for v in p['public_earned_clips']})==7
    assert p['positive']['id'] not in {v['id'] for v in p['public_earned_clips']}
    a,b=d['positive']['rows']
    assert a['incoming']==b['incoming']==p['positive']['incoming']
    assert a['paid'] and a['true_powered_answer'] and a['changed_exact_frames']==0
    assert b['touch'] and b['changed_exact_frames']>0 and not b['paid']
    assert a['touch']['time']==b['touch']['time']
    assert not any(v['nominal']['model_contact'] for v in (a,b))
    assert not d['opens_known_deficit'] and 'known_deficit' not in d
