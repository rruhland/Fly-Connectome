import numpy as np
from scripts.continual import high_window as job, high_window_score as score


def test_budget_preserves_recovery_and_moves_when_released():
    goals = np.zeros((2,21))
    goals[:,7] = [1.,-1.]
    limits = np.array([[.1]*5,[-1.]*5,[1.]*5])
    prefix = np.zeros((20,5))
    prefix[:,1] = .1
    for lead in job.BUDGETS:
        u = job.movement(np.zeros(5),limits,prefix,goals,np.zeros((2,5)),lead)
        np.testing.assert_array_equal(u[0,:20-lead],prefix[:20-lead])
        np.testing.assert_array_equal(u[:,20-lead,0],[.8,-.8])
        assert abs(u).max()<=.8


def test_matched_and_recount():
    d,records,_,_ = score.load()
    report = score.report()
    assert job._read(job.ROOT/'results.json')==report
    assert report['advance'] and not report['pursue20']
    assert report['stats']['missed']['all_nine']['new12']==[6,23]
    assert report['stats']['all']['legal']['union']==[11,13,13]
    assert all(r['far_contact']>job.LEAD for r in records)
    assert (d['tested'][d['role']==0,4]).all()
