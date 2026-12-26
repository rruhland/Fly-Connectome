from scripts.continual.edge_forks_score import scores,risk


def test_a_late_intervention_cannot_erase_an_earlier_hit():
    def tick(now,y,late=False):
        return dict(obs=dict(now=now,samples=[dict(y=y)]),renewed=late)
    r = dict(seed=9,trace=[tick(.25,.067),tick(.5,.06,True)],
             contacts=[dict(time=.1),dict(time=.5,speed=.055,rise=.045),
                       dict(time=.7,speed=.06,rise=.060)])
    q = risk(r)
    assert q['alert']==0 and q['eligible']==1
    assert len(q['at_alert'])==2 and len(q['at_decision'])==1
    r['trace'] = [tick(.25,.067)]
    assert risk(r)['at_decision']==[]


def test_powered_prefix_stops_on_first_speed_or_height_failure():
    for fail in [dict(time=1,speed=.05,rise=.1),dict(time=1,speed=.07,rise=.04499)]:
        assert scores([{},fail,dict(time=2,speed=.06,rise=.1)])==[]
