import numpy as np

from scripts.experimental import tt472_face_preservation as t


def test_observed_exit_ignores_initial_serve():
    d=lambda x,y,v:[x,y,1.,0.,v,0.]
    frames=[[0,d(0,-.71,2),[]],[1,d(0,-.61,2),[]],
            [8,d(.05,-1.20,-2),[]],[20,d(.11,-.70,2),[]],[22,d(.15,-.60,2),[]]]
    row=t.outgoing_vector(dict(track=frames))
    assert np.allclose(row[:3],[21,.13,1.])
    assert t.outgoing_vector(dict(track=frames[:2])) is None


def test_targeted_pose_effect_not_global_damping():
    a=np.eye(3,5); b=np.eye(1,5)
    old=t.inverse(a,b,0.)
    keep=t.inverse(a,b,.65)
    assert np.max(abs(b@keep))<np.max(abs(b@old))
    assert np.array_equal((a@keep)[1:],(a@old)[1:])
