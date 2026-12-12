import numpy as np
from scripts.experimental import tt734_failure_budget as F


def test_precedence_and_disjoint_buckets():
    def label(radius,t,x=0.):
        return F.flags(np.array([radius,x,0.,0.,t])/F.M.SCALE)
    assert label(.08,9.) == ('long',True,True)
    assert label(.065,6.) == ('rim_other',True,True)
    assert label(.02,6.,-.21) == ('outside_other',False,True)
    assert label(.02,4.) == ('outside_other',False,True)
    assert label(.02,6.) == ('inside',False,False)
