import numpy as np

from scripts.experimental import tt468_observed_error_servo as s


def test_measured_error_drives_correct_direction_and_has_a_deadband(monkeypatch):
    class Meter:
        def predict(self, q):
            d=np.zeros((len(q),6));d[:,:3]=np.asarray(q)[:,:3]
            return d
    monkeypatch.setattr(s,"map_board",lambda:Meter())
    geom=np.zeros((7,3))
    model=dict(geometry=geom,tolerance=np.array([.02,.02,.06]),inverse=np.eye(5,3))
    vision=np.array([.10,-1.09,1.,0.,-3.7,0.])
    neutral,_=s.delta(model,vision,[.101,0.,1.,0.,0.],[.101,0.,1.,0.,0.])
    assert np.array_equal(neutral,np.zeros(5))
    advance,_=s.delta(model,vision,[0.,0.,1.,0.,0.],[0.,0.,1.,0.,0.])
    assert advance[0]==s.MAX_RATE and np.all(advance[1:]==0.)


def test_outgoing_plane_requires_two_causal_forward_views():
    a=[.11,-.70,1.,0.,2.,0.]
    b=[.13,-.60,1.1,0.,2.,0.]
    assert np.allclose(s.one_plane([(10,a),(12,b)]),[11.,.12,1.05])
    assert s.one_plane([(10,a),(16,b)]) is None
    assert s.one_plane([(10,a),(11,b[:4]+[-2.,0.])]) is None


def test_public_window_selection_does_not_consult_suppressed_native_contacts():
    events=[{"kind":"legal_return","side":1,"time":.4},
            {"kind":"contact","side":-1,"time":.59},
            {"kind":"legal_return","side":-1,"time":.9},
            {"kind":"contact","side":1,"time":1.02},
            {"kind":"legal_return","side":1,"time":1.5}]
    assert s.public_windows(events)==s.public_windows([e for e in events if e["kind"]=="legal_return"])
    k,a,b=s.public_windows(events)[0]
    assert k==1 and np.isclose(a,.55) and np.isclose(b,1.5)
