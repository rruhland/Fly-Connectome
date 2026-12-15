import numpy as np
from scripts.continual import hidden_grip as j, hidden_grip_score as score


def test_likelihood_uses_outcome_and_gates_misses():
    p = np.full((2,7),1/7)
    value = np.full((2,7,7),.6)
    value[:,:,0] = .1
    side = np.zeros_like(value)
    side[:,:,-1] = .4
    args = (p,value,side,np.zeros(2,int),1,np.array([True,False]),np.array([True,False]))
    updated = j.update('carry',*args)
    assert updated[0].argmax()==6 and updated[1].argmax()==0
    np.testing.assert_allclose(updated.sum(1),1.)
    for k,skip in [('legal',1),('illegal',0)]:
        np.testing.assert_allclose(j.update(k,*args)[skip],p[skip])


def test_current_shot_cannot_influence_itself():
    legal = np.tile(.8*.8**abs(j.EFFECT),(1,4,1,1))
    signed = -j.EFFECT.clip(-1,1)
    model = j.responses(legal,signed)
    def play(go_left):
        def read(t,action,goal):
            return np.ones(1,bool),np.array([go_left])
        return j.process('carry',model,range(4),np.ones(4,int),read)[0]
    a,b = play(True),play(False)
    assert a[0]==b[0] and (a[1:]!=b[1:]).any()


def test_chosen_action_receipts():
    saved = j._read(j.ROOT/'results.json')
    new = score.report()
    for v in (saved,new):
        v.pop('cpu')
    assert new==saved
    assert new['panels']['later']['summary']['3']['passed']
    assert not new['panels']['earned']['summary']['3']['passed']
    assert all(not r['summary']['0']['passed'] for r in new['panels'].values())
