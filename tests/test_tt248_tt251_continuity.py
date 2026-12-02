from pathlib import Path

import numpy as np

from scripts.experimental import tt248_rebound_lease as fixed
from scripts.experimental import tt251_learned_lease as learned
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_verified_same_ball_legal_return_and_unmodified_paid_control():
    res = _read(fixed.ROOT / 'results.json')
    anchor, control = res['arms']
    assert anchor['same_native_first_offer'] and anchor['first_paid'] == [False, True]
    assert anchor['rival'] == [1, 2] and anchor['renewed_ticks'] == 6
    assert control['first_paid'] == [True, True] and control['first_changed_tick'] is None
    witness = _read(fixed.ROOT / 'independent-proof.json.gz')
    assert all(r['launches'] == 1 and r['clearance']['penetration_samples'] == 0 for r in witness['witness'])
    assert witness['motion_echo'][0]['optical_change']['estimated_outgoing_change_mps'][1] > 2.


def test_selection_depends_on_completed_outcome_sign_not_contact_or_preset():
    lesson = _read(learned.LESSON)
    x = np.asarray(lesson['context'])
    assert learned.Receipts(lesson).select(x)[0]
    reversed_outcome = dict(lesson, action_outcomes=dict(release=1.4, carry=0.))
    unresolved = dict(lesson, action_outcomes=dict(release=0., carry=0.))
    assert not learned.Receipts(reversed_outcome).select(x)[0]
    assert not learned.Receipts(unresolved).select(x)[0]
    assert not learned.Receipts(lesson).select(x + 10. * learned.SCALES)[0]
    assert _read(learned.PLAN)['policy_sha256'] == _hash(Path(learned.__file__))
