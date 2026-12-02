import numpy as np

from scripts.experimental.tt398_noisy_teacher import Noise, equally_spaced, noisy_labels


def test_actuator_disturbance_is_seeded_gated_and_bounded():
    dose=np.array([.14,.065,.14,.14,.14]); a=Noise(dose,1); b=Noise(dose,1)
    intended=np.zeros(6); intended[-1]=.12
    x=np.array([0.,-1.,1.05,0.,-2.,.1])
    assert not a.command(intended,None)[1]
    b.command(intended,None)
    for _ in range(60):
        p,on=a.command(intended,x); q,_=b.command(intended,x)
        assert on and np.array_equal(p,q)
        assert np.all(abs(p[:5])<=2*dose) and p[-1]==intended[-1]


def test_dirty_features_use_real_history_but_targets_remove_disturbance():
    stride=np.repeat(.1,6); q=np.zeros(6); actual=np.repeat(.5,6); target=np.repeat(.3,6)
    obs=[0.,-1.,1.05,0.,-2.,.1]
    p=dict(stride=stride,lower=np.repeat(-2.,6),upper=np.repeat(2.,6),
           rows=[[obs,q,j*actual*stride,target,True] for j in range(5)],
           active_controls=5,changed_controls=5,actual_rate_noise_rms=[.2]*6)
    d=dict(cards=[dict(id=1)],rows=[dict(tt398=p,actions=[actual]*5,score=dict(
        learner=1,opponent=2,shots=[dict(side=1,landing=.3)]))])
    rows, _=noisy_labels(d)
    feature,label,_,phase=rows[0]
    assert phase==-1
    assert np.allclose(feature[-5:],.3*actual[:5])
    assert np.allclose(label[:5],target[:5])
    assert np.allclose(label[5:],.16)


def test_equal_dose_sampling_does_not_duplicate_or_reorder():
    assert equally_spaced(list(range(8)),4)==[1,3,5,7]
    assert equally_spaced([],0)==[]
