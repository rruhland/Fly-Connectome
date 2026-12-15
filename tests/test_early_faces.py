import numpy as np
from scripts.continual import early_faces as study, early_faces_score as score


def test_crossing_checks_moving_face_and_radius():
    class Arm:
        def pose(self,q):
            return np.column_stack([q[:,0],q[:,1],np.ones(len(q)),np.zeros(len(q)),np.ones(len(q)),np.zeros(len(q))])
    rows = np.zeros((3,21))
    rows[:,0] = .5
    rows[1,7] = .2
    rates = np.zeros((3,5))
    rates[2,1] = -.1
    path = np.array([[0.,0.,1.026,1.,0.,-2.,0.],[1.,0.,-.974,1.,0.,-2.,0.]])
    result = study.crossing(Arm(),rows,rates,path)
    assert np.isfinite(result).tolist()==[True,False,False]


def test_arrival_and_contact_evidence():
    r = score.report()
    assert r==study._read(study.ROOT/'results.json')
    assert not r['passed']
    assert all(g['contacts']==0 for g in r['main'].values())
