import numpy as np

from scripts.experimental import tt538_learned_half_frame as H


TOY = dict(height=.5, height_scatter=.002, restitution=.85,
           depth_retention=.92, lateral_shift=0., low=[-1.,-1.], high=[1.,1.])


def packet(z,vz):
    return np.array([.03, -.6, z, 0., -4., vz])


def test_leave_observations_intact_and_apply_own_missing_interval():
    m=H.Transition(TOY)
    even=packet(.516,-2.)
    odd=packet(.482,-2.14)
    assert m.step(84,even,0.) is even
    y=m.step(85,odd,H.DT)
    assert y[2]>.5 and y[5]>0. and m.ticks['used']==1
    measured=packet(.515,1.63)
    assert m.step(86,measured,0.) is measured


def test_no_change_without_a_current_falling_even_capture():
    m=H.Transition(TOY)
    x=packet(.52,-2.)
    y=packet(.49,-2.14)
    assert m.step(6,x,2*H.DT) is x
    assert m.step(7,y,3*H.DT) is y
    assert m.step(8,None,None) is None
    assert m.step(9,y,H.DT) is y
    assert not m.ticks['used']


def test_optical_training_does_not_read_native_fields():
    class Public(dict):
        def __getitem__(self,key):
            assert not key.startswith('native')
            return super().__getitem__(key)
    x=packet(.516,-2.)
    base=packet(.481,-2.15)
    y=packet(.515,1.67)
    y[1]-=.064
    rows=[Public(base=x,stock_sample_age=0.),
          Public(used=y,base=base,odd_sample_age=0.,stock_sample_age=H.DT,odd_used=True)]
    assert len(list(H.transition_samples(rows)))==1
