import numpy as np

from scripts.experimental import tt265_wing_preparation as pilot
from scripts.experimental.tt19_view_full_game import digest_json
from scripts.experimental.tt4_transfer_trial import _read


def test_public_gate_needs_wing_prediction_and_real_early_inward_vision():
    x = np.array([.10,.36,1.12,.61,-4.35,-.39])
    assert pilot.public_wing(x)[0] == 1
    x[[0,3]] *= -1
    assert pilot.public_wing(x)[0] == -1
    x[3] = 0.
    assert pilot.public_wing(x) is None
    x[4] *= -1
    assert pilot.public_wing(x) is None
    assert pilot.public_wing(None) is None


def test_bilateral_credit_is_signed_by_experience_and_does_not_reward_a_touch():
    bank = pilot.Credit()
    assert bank.choose(1, True) == 'prep'
    assert bank.choose(1, False) == 'stock'
    bank.update(1, 'prep', False)
    assert bank.choose(1, True) == 'stock'
    assert bank.choose(-1, True) == 'prep'
    bank.update(-1, 'prep', True)
    bank.update(-1, 'stock', False)
    assert bank.choose(-1, False) == 'prep'
    assert bank.choose(1, False) == 'stock'


def test_native_negative_is_complete_and_chronological():
    rows = _read(pilot.ROOT/'practice.json.gz')['rows']
    result = _read(pilot.ROOT/'practice-results.json')
    assert not result['frozen_candidate']
    assert result['true_exact_wing_conversions'] == result['exact_legal_losses'] == 0
    first, second = (r['tt265'] for r in rows)
    assert first['after'] == {'left':{'stock':[], 'prep':[]}, 'right':{'stock':[], 'prep':[0]}}
    assert second['before'] == digest_json(first['after'])
    assert second['after']['left']['prep'] == [0]
    assert [r['tt265']['decisions'][0]['actual_signed_ticks'] for r in rows] == [13,18]


def test_independent_replay_has_no_fixture_penetration():
    proof = _read(pilot.ROOT/'native-proof.json')
    assert len(proof['rows']) == 2
    assert all(r['replay']['launches'] == 1 and r['replay']['clearance']['penetration_samples'] == 0
               for r in proof['rows'])
    assert proof['rows'][0]['departure_delta_mps'][1] < -6
