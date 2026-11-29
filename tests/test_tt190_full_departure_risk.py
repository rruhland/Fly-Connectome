"""Guarded choices and actual paired archived evidence for TT190."""

import pytest

from scripts.experimental import tt190_full_departure_risk as t
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_small_synthetic_difference_keeps_nominal_tactical_action():
    assert t.material_choice([{'mean_height':1.01},{'mean_height':1.02}],'mean_height',0) == 0
    assert t.material_choice([{'mean_height':1.04},{'mean_height':1.02}],'mean_height',1) == 0
    assert t.material_choice([{'bad_geometry':-.3},{'bad_geometry':-.1}],'bad_geometry',0) == 1


def test_exact_common_physical_rosters_fail_to_justify_predicted_native():
    a=_read(t.OUT)
    assert a['protocol']==_hash(t.PLAN)
    assert a['worth_bounded_predicted']==[]
    assert a['new_native_simulations']==a['new_live_games']==0
    ex=a['comparisons']['held']; tr=a['comparisons']['train']
    assert (tr['n'],ex['n'])==(32,17)
    assert (ex['physical_common_draws'],ex['synthetic_cached_rollouts'])==(102,340)
    assert ex['both_legal_and_tactical_gap']==13
    assert ex['hindsight_same_guard_best_over_tactical']['mean']==pytest.approx(4/102)
    tail=ex['metrics']['low_tail_learned']['guarded']
    assert len(tail['switches'])==6
    assert len(tail['improved'])==2 and len(tail['worsened'])==1
    assert tail['real_paid_change']['mean']==pytest.approx(1/102)
    assert tail['real_paid_change']['ci95'][0]<0
