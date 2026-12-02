from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.experimental import tt307_physical_report as report


def test_longest_variation_handles_zero_or_one_observed_bounce():
    row={'shot':{'id':1},'score':{'learner':0},'placements':{'delivered':[]},'events':[]}
    track={'actual_simulated_s':1.1,'requests':[]}
    data=report.longest_variation(row,track)
    assert data['offers']==0 and data['successive_bounce_distance_m'] is None
    row['placements']['delivered'].append(dict(near_bounce=dict(time=.9,location=[-.3,-1.,.76])))
    row['events'].append(dict(kind='bounce',side=1,time=.9,incoming=[0.,-3.,-4.]))
    data=report.longest_variation(row,track)
    assert data['offers']==data['bounce_decimeter_cells']==1
    assert data['pre_near_bounce_speed_mps']==[5.,5.,5.]
    assert data['successive_bounce_distance_m'] is None


def test_extra_timed_patch_keeps_an_actual_no_touch_miss_and_original_proof_label():
    row=dict(placements=dict(requested=[dict(time_s=.1)],delivered=[
        dict(leg=0,near_bounce=dict(time=.8,location=[-.2,-.8,.76]),near_contact=None)]),events=[] ,actions=[[0.]*6])
    expected=np.zeros((2,7))
    def base(a,card,row):
        assert report.audit.timed_path(None,{'leg':0},[]) is expected
        return dict(id=9,requests=[dict(leg=0,delivery=True,paid=False,proof='unverified')])
    w=dict(cell=[-4,19,2],state=[.5,-.35,-1.25,.975,0,-3.5,0],program='real')
    with patch.object(report,'BASE_REPLAY',base),patch.object(report.audit,'timed_path',lambda *a:expected),\
         patch.object(report.opponent,'atlas',lambda:SimpleNamespace(scan=lambda path:[w] if path is expected else [])):
        actual=report.proof_replay(SimpleNamespace(data=SimpleNamespace(time=1.)),{},row)['requests'][0]
    assert actual['proof']=='timed_other_patch' and actual['primary_TT286_proof']=='unverified'
    assert actual['outcome']=='no_touch' and actual['opening'] and not actual['paid']
    assert report.regions(actual)==['left_wing','low_z_lt_1.0']
