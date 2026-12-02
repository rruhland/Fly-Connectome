import numpy as np

from scripts.experimental import tt416_intent_policy as e, tt416_intent_practice as t


def test_only_achieved_crossings_define_a_goal():
    assert e.descriptor({'crossings':[[110,.1,1.1],None]}) is None
    np.testing.assert_allclose(e.descriptor({'crossings':[[110,.1,1.1],[116,.25,1.23]]}),
                               [.25,1.23,.15,6])


def test_cost_intent_cannot_relabel_simulated_legality():
    y=np.zeros((3,13));y[:,0]=[1,1,float('nan')];y[:,3]=[-.25,.25,0.]
    feedback=np.zeros((3,9));l1,a=t.intent_cost(-.42)(y,feedback);l2,b=t.intent_cost(.42)(y,feedback)
    np.testing.assert_array_equal(a,b)
    assert l1[0]<l1[1] and l2[0]>l2[1] and l1[2]==l2[2]


def test_miss_or_unseen_context_cannot_supply_false_goal():
    q=np.zeros(len(e.CONTEXT_SCALE)); achieved=np.zeros((3,len(e.GOAL_SCALE)))
    m={'winning_x':np.stack((q,q+.01,q+.05)),'winning_g':achieved,
       'other_x':np.empty((0,len(e.CONTEXT_SCALE))),'other_g':np.empty((0,len(e.GOAL_SCALE)))}
    np.testing.assert_array_equal(e.goal_choice(m,q),achieved[0])
    assert e.goal_choice(m,q+10) is None


def test_benchmark_launches_disjoint_from_training_and_tt415():
    p=t.seal();before={x['id'] for x in p['training']};later={c['id'] for c in p['decks']['wide']['assessment']}
    assert len(later)==t.N and not before&later and not any(i%16==7 for i in later)
