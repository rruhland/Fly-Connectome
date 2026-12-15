from scripts.continual import grip_switch_score as s


def test_nearest_sign_and_missing_cue():
    memory = [(1.,.12),(1.,-.12),(1.09,.12)]
    assert s.choose('cold',memory,1.01)=='negative'
    assert s.choose('cold',memory,1.1)=='positive'
    for key in (None,1.045):
        assert s.choose('cold',memory,key)=='reset'
        assert s.choose('frozen',memory,key)=='zero'
        assert s.choose('wins',memory,key)=='zero'
        assert s.choose('last',memory,key)=='positive'
    assert s.choose('zero',memory,1.)=='zero'


def test_filter_feedback_on_selected_trace():
    updates = [[0,11,dict(estimate=None)],[1,25,dict(estimate=.1)],[2,60,dict(estimate=-.1)]]
    point = dict(credit=[dict(legal=x) for x in (True,True,False)],windows=[{}]*3)
    game = dict(impulse=dict(updates=updates),points=[point])
    assert s.evidence(game,'wins')==s.evidence(game,'both')==dict(shot=1,legal=True,value=.12)
    assert s.evidence(game,'faults')==dict(shot=2,legal=False,value=-.12)
    updates.pop()
    assert s.evidence(game,'faults') is None


def test_replay_catalog():
    out = s.report()
    assert out==s._read(s.ROOT/'results.json')
    assert all(p['outcomes']['arm_fault']==16 for p in out['panels'].values())
    assert all(r['policy']=='reset' for r in out['history']['reset'])
    assert all(r['write'] is None for r in out['history']['frozen'])
