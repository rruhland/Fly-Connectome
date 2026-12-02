import numpy as np

from scripts.experimental import tt372_reversal_reserve as t


def test_enter_to_reverse_clock_measures_late_signed_motion():
    values=np.array([.2,.4,.5,.7,.3,.1,-.01,-.07,-.12,-.5,-.6,-.7])
    y=np.r_[0,np.cumsum(values*t.DT)]
    rows=[dict(blade=[0,v,0]) for v in y]
    x=t.calculator(rows,t.WORLDS[0],1)
    assert x['reverse_speed_first_threshold_clocks']==5
    assert x['enter_signed_speed_mps']>.69 and x['reverse_signed_speed_mps']>.69


def test_physical_room_is_not_falsely_promoted():
    p=t._read(t.PLAN);z=t._read(t.RESULT)
    assert z['protocol_sha256']==t._hash(t.PLAN)
    assert z['actual_rows']==16 and z['no_CAD_penetration'] and not z['opens_scored']
    assert sum(t._read(f)['clearance']['samples'] for f in (t.ROOT/'physical').glob('*.json'))==2832
    assert all(v['minimum_reversal_mps_gain']<0 for v in z['capacity_cross_context'])
    actual={t._read(f)['id'] for f in (t.ROOT/'physical').glob('*.json')}
    assert actual==set(t.TRAIN)
    assert {c['id'] for c in p['cases'] if c['access']!='scored_practice'}=={t.HELD,t.PAID}
