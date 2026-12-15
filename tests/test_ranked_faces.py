import numpy as np
from scripts.continual import ranked_faces_score as study


def test_two_branches_share_bins_but_keep_signs():
    poses = np.zeros((5,21))
    poses[:,7] = [-1,-1,1,1,1]
    poses[:,8] = [0,.2,0,0,.3]
    order = study.job.choose(np.arange(5),poses,np.zeros(6),lambda i:i!=2)
    assert order.tolist()==[0,3,1,4]


def test_selection_replayed():
    r = study.report()
    assert r==study._read(study.ROOT/'results.json')
    assert not r['passed'] and not r['hard']['feasible']
