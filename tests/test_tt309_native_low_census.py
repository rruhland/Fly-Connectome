import numpy as np

from scripts.experimental.tt309_native_low_census import anchored, classify


def path(zmid):
    return np.array([[0.,.35,-1.38,.955,.1,-3.,.3],
                     [.023,.355,-1.45,zmid,.1,-3.,.3],
                     [.057,.36,-1.56,.990,.1,-3.,.3]])


def test_a_middepth_touch_never_counts_the_unobserved_deep_suffix():
    p=path(.979)
    full=classify(p,dict(matched=True,index=2),None)
    cut=classify(p,dict(matched=True,index=1),{'measured':True})
    assert full['low']=='throughout' and full['depth_y_m']==[-1.4,-1.55]
    assert cut['low']=='observed_prefix_only' and cut['depth_y_m']==[-1.4,-1.45]
    assert cut['coverage']=='contact_truncated_inside_interval'


def test_high_midpoint_and_wrong_actual_anchor_both_prevent_low_certificate():
    p=path(1.008)
    receipt=anchored(p,dict(pre_touch=p[-1,1:].tolist()),0.)
    assert receipt['matched']
    assert classify(p,receipt,None)['low']=='not_low_somewhere'
    receipt=anchored(p,dict(pre_touch=np.r_[.40,p[-1,2:]].tolist()),0.)
    assert not receipt['matched']
    assert classify(p,receipt,None)['low']=='unknown'
