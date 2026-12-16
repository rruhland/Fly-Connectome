from scripts.continual import unassisted_score as score


def test_issued_rates_and_native_replay():
    assert score.report()==score._read(score.ROOT/'results.json')


def test_no_teacher_path_or_movement_before_earned_cue():
    from scripts.experimental import tt1065_rotary_transfer as body
    agent = score.game.Rally(body.Arm(),True)
    agent.begin(1)
    agent.point()
    assert not agent.step(False,[0.,0.,1.,0.,-2.,1.],None,None).any()
    assert not agent.step(True,None,None,None).any()
    assert not agent.requests
