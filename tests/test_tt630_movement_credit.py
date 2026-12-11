import numpy as np

from scripts.experimental import tt630_movement_credit as T


def test_online_direction_transfer_and_resume():
    f = T.code(np.arange(21),np.zeros(21))
    delta = np.zeros((T.N,5))
    delta[3,1] = .5
    e = dict(feature=f.tolist(),influence=delta.tolist())
    for success in (True,False):
        m = T.Memory("carry")
        m.update(e,success)
        np.testing.assert_allclose(m.read(f),.5*(float(success)-.8)*delta)
        assert m.state()==T.Memory("carry",m.state()).state()
        assert m.n==1 and m.wins==int(success)


def test_controls_and_unobserved_never_write():
    for key in ("prior","frozen","carry"):
        m = T.Memory(key)
        initial = m.state()
        for y in (True,False):
            m.update(None if key=="carry" else {},y)
        assert m.state()==initial
