import numpy as np

from scripts.experimental import tt436_paired_effect_transfer as t, tt436_public_plane as plane


def test_direction_reversal_has_equal_and_opposite_prediction():
    X=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
    y=np.array([.1,-.1,.7,-.7])
    m=t.fit(X,y,np.arange(4),.05)
    p=np.array([.3,-.2])
    assert X.shape==(4,2) and m.shape==(2,)
    assert np.allclose(p@m,(-p)@(-m))
    assert np.allclose(m,t.fit(-X,-y,np.arange(4),.05))


def test_one_plane_uses_crossing_clock_and_never_invents_missing_visibility():
    row=t.Contrast(7,1,0,'mirror',np.ones(40),np.zeros(12),None,np.array([1.,2.,3.,.5,0.]),{})
    f=lambda v:dict(outgoing_optical=dict(crossings=[None,v]))
    a,b=f([14.,.03,.99]),f([16.,.01,.95])
    out=plane.replace_target(row,a,b)
    assert np.allclose(out.value,[.01,1.,.02,.5,0.])
    assert np.isnan(plane.replace_target(row,a,f(None)).value[:3]).all()


def test_native_exit_skips_later_table_and_next_contact():
    d=dict(touch=dict(time=1.0),events=[
        dict(time=1.01,collider='table',velocity=[0.,0.,0.]),
        dict(time=1.025,collider='learner_racket',velocity=[1.,3.,2.]),
        dict(time=1.22,collider='learner_racket',velocity=[9.,9.,9.])])
    assert np.array_equal(t.native_exit(d),[1.,3.,2.])
    d['touch']=None
    assert t.native_exit(d) is None
