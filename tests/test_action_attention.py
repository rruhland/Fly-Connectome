import numpy as np
from scripts.continual import action_attention_score as score


def test_chosen_feedback_only_after_launch():
    calls = []
    def read(i,h):
        calls.append((i,h))
        return False
    act = score.play(np.zeros((5,1)),np.array([3,3,6,6,8]),'soft',3,read,[])
    np.testing.assert_array_equal(act,[0,0,1,1,2])
    assert calls==list(enumerate(act))


def test_return_to_key_and_masks():
    a,b = np.array([0.]),np.array([8.])
    soft = score.agent.Attention(2)
    soft.update([(a,0,False),(b,0,True)])
    assert soft.choose(a)==1 and soft.choose(b)==0
    for name in ('wins','faults'):
        agent = score.agent.Attention(2,name)
        agent.update([(a,0,False),(b,0,True)])
        assert len(agent.memory)==1 and agent.memory[0][2]==int(name=='wins')


def test_replay_scores_and_integrity():
    d = score._read(score.ROOT/'results.json.gz')
    assert all(score.digest(k)==v for k,v in d['pins'].items())
    for data in d['data'].values():
        assert data['passed']==score.judge(data['stats'])
        launches = set()
        for runs,s in zip(data['runs'],data['stats'],strict=True):
            assert len(runs)==6 and score.summarize(runs)==s
            assert launches.isdisjoint(runs[0]['launch'])
            launches.update(runs[0]['launch'])
            for r in runs:
                assert r['actions']['wins']==r['actions']['fixed0']
                assert all(st<=w for k in r['stable'] for st,w in zip(r['stable'][k],r['legal'][k],strict=True))
