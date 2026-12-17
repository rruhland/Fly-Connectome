from scripts.continual.after_wrist_score import paired,physical,sensor


def test_retention_requires_first_openings_and_all_returns():
    base = [1]*24
    v = base.copy()
    v[0] = 0
    assert not paired(v,base)['interference']
    v[3],v[5],v[6] = 0,4,2
    assert paired(v,base)['interference']
    v[5] = 1
    v[7] = 1
    v[6] = 2
    base[7] = 0
    d = paired(v,base)
    assert d['opening_change']==-1 and d['first_opening_change']==-2 and d['interference']
    assert paired([1]*24,[5]*24)['interference']


def test_angle_comparison_excludes_contact_and_later_motion():
    def game(offset,hit):
        obs = [[False,None,[v]*5,[0.]*5] for v in [0.,offset,4*offset]]
        p = dict(obs=obs,placements=dict(delivered=[dict(near_contact=dict(step=hit))]))
        return dict(requests=[dict(tick=0)],points=[p])
    d = physical(game(.3*sensor.UNIT,2),game(0.,3))
    assert d['ticks']==2 and d['readings']==10 and d['rounded_changed']==0
    assert d['angle']==.3*sensor.UNIT
