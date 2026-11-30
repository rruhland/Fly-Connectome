import numpy as np

from scripts.experimental import tt225_transition_curriculum as c
from scripts.experimental.tt4_transfer_trial import _read


def test_correlated_practice_draw_changes_transitions_not_continuous_margins():
    rng=np.random.default_rng(225)
    a,b=rng.random((2,40_000))
    assert np.array_equal(c.correlated_uniform(a,b,0),b)
    z=c.correlated_uniform(a,b,.8)
    assert .74<np.corrcoef(z,a)[0,1]<.83
    assert np.max(abs(np.quantile(z,np.arange(.1,1,.1))-np.arange(.1,1,.1)))<.009


def test_held_actual_support_identifies_height_not_transition_strain():
    d=_read(c.ROOT/'screen.json')
    assert sum(r['first_three_offers'] for r in d['counts'].values())==575
    assert sum(v['alignment']['n'] for v in d['transitions'].values())==336
    for part in d['transitions'].values():
        a=part['alignment']
        assert a['signed_correlations']['next_minus_prev_lateral']>.98
        assert a['near_lateral_goal']['mean_contact_travel_m']<.40*a['far_lateral_goal']['mean_contact_travel_m']
        assert a['near_lateral_goal']['mean_precontact_rate_rms']<a['far_lateral_goal']['mean_precontact_rate_rms']
        assert part['model']['change']>0
    rows=d['novel_ladder']
    assert (rows['low-center']['offered'],rows['low-center']['paid'])==(29,0)
    assert (rows['low-wing']['offered'],rows['low-wing']['paid'],rows['low-wing']['clean'])==(72,29,2)
    bridge=d['contact_bridge']['low_misses_depth_bridge']
    assert all(not v['transverse_patch_support'] for v in bridge.values())
    assert not d['relaxed']['geometrical_bridge']['low-center']['transverse_patch_support']
