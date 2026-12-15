import numpy as np
from scripts.continual import mount_access as mount,mount_access_score as geometry
from scripts.continual import workspace_motor_score as native,optical_practice_score as optical


def test_interpolated_flight_preserves_time_and_position():
    times = np.linspace(.1,.6,151)
    path = np.stack([times,3*times,1-4*times,2*times,np.full_like(times,3),
                     np.full_like(times,-4),np.full_like(times,2)],axis=1)
    samples = np.array([.1,.204,.487,.6])
    x = mount.at(path,samples)
    np.testing.assert_allclose(x[:,:4],np.column_stack([samples,3*samples,1-4*samples,2*samples]))


def test_screen_reproduces_known_winners_without_changing_stand():
    result = geometry.report()
    assert result['accurate'] and result['chosen'] is None
    assert result['scores'][0]['observed']['positive'][1]==[44]*4
    assert not any(s['invalid'] or s['gap']<=0 for s in result['scores'])
    assert result['scores'][1]['low_added']==[15,22]
    assert result['scores'][1]['lost']==[55]


def test_opportunities_and_measured_motion_remain_separate():
    z,r,_,d,_ = native.load(set())
    original = z['outcome'][:,:4]
    y = d['outcome']
    assert not y[~np.isfinite(r[...,0])].any()
    assert (original[...,0].any(1)|y[...,0].any((1,2))).sum()==55
    assert (original.all(2).any(1)|y.all(3).any((1,2))).sum()==50
    assert y[...,0].sum((0,2)).tolist()==[300,170]
    assert not np.any(y[...,1:].any(-1)&~y[...,0])


def test_loaded_travel_only_after_disjoint_comparison():
    d = optical.report()
    assert d['travel'] and d['chosen']=='loaded'
    assert d['train']['loaded']['legal']==269
    for panel in d['panels']:
        assert panel['loaded']['first']>panel['original']['first']
        assert not panel['loaded']['legal_losses']
