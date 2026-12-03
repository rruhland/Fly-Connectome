import numpy as np
from scripts.experimental import tt420_autonomous_rate as e


def test_goal_gate_depends_only_on_current_public_approach():
    assert e.valid_cue(np.array([.2,-.58,1.,.1,-3.1,.3]))
    assert not e.valid_cue(np.array([.2,-.58,1.,.1,3.1,.3]))
    assert not e.valid_cue(np.array([.2,-.28,1.,.1,-3.1,.3]))
    assert not e.valid_cue(None)


def test_fresh_enrollment_disjoint_and_uses_own_residue():
    p=e.seal(); q=e.old_study.seal()
    previous={x['id'] for x in q['training']}|{x['id'] for x in q['decks']['wide']['assessment']}
    trials={x['id'] for x in p['decks']['wide']['assessment']}
    assert len(trials)==e.N
    assert not trials&previous
    assert all(i%16==5 for i in trials)


def test_support_gate_chooses_issued_rate_neighborhood_not_only_optical_goal():
    from scipy.spatial import cKDTree
    from scripts.experimental import tt420_supported_goal as g

    now=np.zeros(16);context=np.zeros((2,16))
    feature=np.zeros(38); achievable=np.zeros(38);achievable[27:31]=[4.,0.,0.,0.]
    desired=np.array([[0.,0.,0.,0.],[4.,0.,0.,0.]])
    obj=dict(winning_x=context,winning_g=desired)
    goal,d=g.supported(obj,cKDTree(achievable[None,:]),now,feature)
    np.testing.assert_array_equal(goal,desired[1])
    assert d==0.
    none,d=g.supported(obj,cKDTree((achievable+40)[None,:]),now,feature)
    assert none is None


def test_replication_keeps_six_per_requested_quartile():
    from collections import Counter
    from scripts.experimental import tt420_replication as r

    p=r.seal()
    marks=p['allocated']
    actual=Counter(marks[str(q['id'])]['quartile'] for q in p['decks']['wide']['assessment'])
    assert actual=={1:6,2:6,3:6,4:6}
    assert all(r.L.OP.draw(q,0)[0]==marks[str(q['id'])]['requested_x'] for q in p['decks']['wide']['assessment'])
