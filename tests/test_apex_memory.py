import numpy as np
from scripts.continual import apex_memory as policy,apex_memory_score as score


def test_each_readable_apex_can_correct_immediately():
    for role in policy.ROLES:
        model = policy.Feedback(role)
        x = np.array([0.,0.,1.1,0.,0.,.1])
        for i in range(2):
            model.observe(2*i,x,1.)
            model.observe(2*i+1,x*[1,1,1,1,1,-1],1.)
        assert len(model.events)==2
        a,b = [z[-1] for z in model.events]
        assert (a>0)==(role!='frozen')
        assert (b>a)==(role=='online')


def test_reissue_apex_updates():
    assert score.report()==score._read(score.ROOT/'results.json')
