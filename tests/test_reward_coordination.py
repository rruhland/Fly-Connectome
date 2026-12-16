import numpy as np
from scripts.continual import reward_coordination as policy,reward_coordination_score as score


def test_credits_are_signed_and_prefix_limited():
    wins = np.zeros((15,10),bool)
    wins[0,3] = wins[5:,7] = True
    model = policy.train(wins)
    assert model['earned'][2]<0<model['earned'][3]
    np.testing.assert_allclose(model['one'],model['five'])
    assert model['one'][2]==0
    for v in model.values():
        assert np.linalg.norm(v)<=policy.STEP+1e-12
    assert not policy.train(~wins|wins)['earned'].any()


def test_reissue_practice_and_transfer():
    assert score.report()==score._read(score.ROOT/'results.json')
