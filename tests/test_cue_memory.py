import numpy as np
from scripts.continual.cue_memory import Memory, key, RULE
from scripts.continual.cue_memory_score import run


def test_score_only_updates_selected_policy_and_resets():
    f = np.ones(6)
    m = Memory([],[])
    assert m.predict(f)==RULE
    m.write(f,RULE,False)
    assert m.predict(f)!=RULE and np.isnan(m.y[-1][:RULE]).all()
    m.write(f,3,True)
    assert m.predict(f)==3
    m.reset()
    assert m.predict(f)==RULE
    np.testing.assert_array_equal(key(f),key(f*[-1,1,1,-1,1,1]))


def test_unchosen_outcomes_cannot_influence_later_choices():
    x = np.arange(3)[:,None]*.001+np.ones((3,6))
    y = np.zeros((3,10),bool)
    def play(y):
        return run(([],[]),(x,y,y,[1,2,3]),'cold',[-1]*3)['action']
    a = play(y)
    other = ~y
    other[np.arange(3),a] = False
    assert play(other)==a
