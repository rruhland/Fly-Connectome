import numpy as np
from scripts.continual import intercept_depth as job,intercept_depth_score as score


def test_only_low_descending_forecasts_and_no_time_reversal():
    f = np.array([[0.,h,.39,0.,-3.,v] for h,v in ((1.,-.2),(.8,.1),(.9,-1.))])
    np.testing.assert_array_equal(job.selected(f),[False,False,True])
    front = job.trajectory(f[2],-1.50,-1.43)
    rear = job.trajectory(f[2],-1.75,-1.58)
    assert front[:,0].max()<f[2,2]<rear[:,0].min()
    assert front[:,3].min()>f[2,1]>rear[:,3].max()


def test_missing_slots_never_credited_and_actual_depth_measured():
    s = score.report()
    assert s['uncovered_later']==7 and s['all_later']==14
    assert s['front']['options'][-1]==15
    assert s['front']['hit']==12 and s['front']['legal']==0
    assert s['donor']['legal']==4 and s['donor']['stable']==3
    assert sum(x>=-1.50 for x in s['front']['contact_depth'])==3
    assert not s['advance']
