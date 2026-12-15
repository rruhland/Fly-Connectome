from scripts.continual.delivery_audit import transition, check, game


def test_change_is_per_point_and_spin_is_vector():
    a = dict(x=0.,depth=1.,angle=0.,pace=3.,rise=2.,spin=[-11.,0.,0.])
    b = dict(a,x=.24,spin=[11.,0.,0.])
    assert transition(b,a)['spin'] and not transition(b,a)['multi']
    c = dict(a,x=.24,angle=15.)
    assert transition(c,a)['multi'] and not transition(c,a)['repeated']
    assert transition(a,dict(c,multi=True))['repeated']


def test_defense_after_unsuccessful_wide_attempt():
    v = [1.,2.,3.]
    fix = dict(support=dict(inward_mps=1.),predicted_departure=v,predicted_departure_spin=v,
               native_forecast_bounce=v)
    s = check(dict(wide_defense={'profile':'attempt'},defense=fix),
              dict(near_bounce=dict(location=v)),dict(velocity=v,spin=v))
    assert s['atlas']=='TT256' and s['dv']==s['dw']==s['db']==0


def test_no_playable_feed_is_neutral():
    p = dict(reason='no_playable_feed',opening_count=0,closing_count=0,
             placements=dict(delivered=[]),credit=[],windows=[])
    g = dict(complete=True,returns=0,points=[p,dict(p,reason='arm_fault')])
    assert game(g,None)==[]
