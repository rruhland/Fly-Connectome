import numpy as np
from scripts.experimental import tt688_shared_practice as S


def test_correction_requires_two_distinct_rescues_and_retention():
    grades = np.zeros((5,4,3))
    grades[:,0,1] = [0,0,0,1,1]
    grades[:,1,1] = [1,1,0,1,1]
    grades[:,2,1] = [1,1,1,0,1]
    grades[:,3,1] = [0,1,1,1,1]
    pick,mask = S.decide(grades,np.array([0,0,1,2,3]),2)
    assert pick==3
    assert mask.tolist()==[True,False,False,True]


def test_subset_excludes_held_family_and_caps_training_siblings():
    dist = np.array([np.inf,0.,.2,.1,.3,.4])
    assert S.subset(dist,np.array([0,1,1,1,2,3]),4)==[1,3,4,5]


def test_held_grade_cannot_change_decision():
    def trial(i):
        g = np.zeros((4,3))
        g[1,1] = 1.
        return dict(parent=i,i=i,optical=[0.],execution=[0.],grades=g)
    rows = [trial(i) for i in range(13)]
    for role in S.ROLES:
        before = S.assess(rows,rows[:1],role)[1][0]
        rows[0]["grades"][:,1] = 1.-rows[0]["grades"][:,1]
        after = S.assess(rows,rows[:1],role)[1][0]
        assert before["pick"]==after["pick"]==1
        assert 0 not in after["neighbors"]


def test_motor_offsets_are_signed_and_coherent():
    d = S.offsets()
    assert d.shape==(33,50)
    assert not d[0].any()
    np.testing.assert_array_equal(d[1:17],-d[17:])
