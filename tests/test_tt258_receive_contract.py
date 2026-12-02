import numpy as np
import pytest

pytest.importorskip('mujoco')

from scripts.experimental import tt258_receive_contract as contract


def test_crossing_uses_oncoming_actual_native_knots():
    p=np.array([[0.,.02,-1.50,1.07,.3,-3.,1.,20.,-8.,1.],
                [.02,.04,-1.54,1.11,.31,-2.9,.9,19.,-8.,1.]])
    np.testing.assert_allclose(contract.crossings(p),p.mean(axis=0))
    assert contract.crossings(p[::-1]) is None
    assert contract.crossings(p, -1.58) is None


def test_eligible_failed_far_hit_and_failed_near_flight_are_distinct_from_legal_offers():
    reqs=[{'leg':0,'time_s':0.,'target':[0.,-1.,1.,4.],'draw':'random'},
          {'leg':1,'time_s':2.,'target':[.1,-1.,1.,4.],'draw':'random'}]
    row={'placements':{'requested':reqs,'delivered':[{'leg':0}]},
         'events':[{'time':.7,'kind':'legal_return','side':1},
                   {'time':1.4,'kind':'legal_return','side':-1},
                   {'time':2.3,'kind':'legal_return','side':1},
                   {'time':2.7,'kind':'point','reason':'second_bounce'}]}
    assert [a['kind'] for a in contract.attempts(row)]==['legal_delivery','far_no_hit_after_legal_incoming']
    row['events'].insert(-1,{'time':2.4,'kind':'contact','side':-1})
    assert contract.attempts(row)[1]['kind']=='far_hit_illegal_or_no_bounce'
    row['events']=row['events'][:2]+row['events'][-1:]
    assert contract.attempts(row)[1]['kind']=='prior_near_not_delivered'


def test_conditional_dynamic_counts_retain_overflow_cells_and_missing_plane():
    common=dict(leg=0,paid=False,touched=False,kind='outside_outer_reach',atlas_supported=False,
                atlas_geometry=None,goal_error_vec=None,planned_atlas=False,bounce=[0.,-.4,.76],far_velocity_and_spin=None)
    rows=[dict(common,measure=None),dict(common,measure=[.90,1.36,2.2,1.8,-.12,35.,.02,-1.])]
    result=contract.quality_table(rows)
    assert result['all']['legal_offers']==2
    assert result['all']['measured_plane_crossings']==1
    node=result['all']['actual_placement_by_dynamics']['4/5']
    assert node['dynamic_band_occupancy']=={'pace':{0:1},'rise':{4:1},'spin_x':{4:1}}


def test_primary_denominator_keeps_the_point_with_no_legal_offer():
    games=[dict(arm=8,opponent=9,offers=[{}],requests=[],terminal='floor'),
           dict(arm=0,opponent=0,offers=[],requests=[],terminal='out')]
    score=contract.quality_groups(games)
    assert score['arm']['zero']==1 and score['arm']['median']==4.
    assert score['no_legal_opening']==1 and score['assigned_games']==2
    assert score['descriptive_given_actual_opening']['median']==8.


def test_pairing_uses_far_separation_not_near_reaction():
    from scripts.experimental.tt258_matched_receives import arrival

    offer=dict(far_contact={'time':1.},near_bounce={'time':2.},near_contact={'time':2.4})
    departing={'time':1.01,'kind':'separation','collider':'rival_racket','velocity':[.1,-3.,.5]}
    x=arrival([departing],offer)
    assert arrival([departing],dict(offer,near_contact=None))==x
    assert arrival([dict(departing,velocity=[.1,-4.,.5])],offer)!=x
