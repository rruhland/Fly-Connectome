import copy
import numpy as np

from scripts.experimental import tt213_delayed_innovation as optics


def frame(i,z):
    return dict(t=i*optics.DT,raw=np.array([.2, -.30-i*.10, z]),old=None)


def test_later_measurements_cannot_change_earlier_public_features():
    original=[frame(i,1.25-.03*i) for i in range(6)]
    variant=copy.deepcopy(original)
    variant[4]['raw'][2]+=.30
    a=optics.causal_features(original)
    b=optics.causal_features(variant)
    for u,v in zip(a[:4],b[:4],strict=True):
        if u['x'] is None:assert v['x'] is None
        else:assert np.array_equal(u['x'],v['x']) and np.array_equal(u['base'],v['base'])
    assert not np.array_equal(a[4]['x'],b[4]['x'])


def test_wait_for_actual_delayed_frame_and_ignore_missing_labels():
    x=np.zeros(len(optics.PATCH))
    model=optics.Analog([[(x,np.zeros(3))] for _ in optics.H])
    r=dict(t=0.,raw=np.array([.12,-.30,1.1]),x=x,base=np.zeros((3,3)))
    model.new(r)
    assert model.updates==0
    model.new(dict(r,t=optics.DT,raw=None,x=None,base=None))
    assert model.updates==0
    model.new(dict(r,t=2*optics.DT))
    assert model.updates==1 and len(model.memory[0])==0 and len(model.memory[1])==1


def test_shared_carrier_bounces_before_projecting_to_next_observed_centers():
    state=np.array([.2,-.82,.82,.1,-3.,-2.5])
    result=optics.transport(state)
    assert np.all(result[:,2]>=optics.BOUNCE_Z)
    assert result[1,2]>result[0,2]


def test_stock_admission_carrier_does_not_project_through_visible_table():
    from scripts.experimental import tt213_projection_audit as audit

    public=np.array([.2,-.69,.90,0.,-3.8,-3.0])
    assert optics.project(public)<.50
    assert audit.fixed_projection(public)>optics.BOUNCE_Z
