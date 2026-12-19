import numpy as np
from scripts.continual import response_history as job


def observer(role):
    return job.History(np.array([[.1]*5,[-1.]*5,[1.]*5]),role)


def test_idle_ticks_cannot_generate_memory():
    m = observer('history')
    q = np.zeros(5)
    m.start(q)
    for _ in range(8):
        m.action(q,q,q)
    assert not m.counts.any()
    m.action(q,q,np.full(5,.3))
    assert not m.counts.any()
    m.action(q+.02,q,q)
    np.testing.assert_allclose(m.counts.sum(),1.)
    assert m.counts.argmax()<8


def test_average_persists_across_starts_and_rotation_moves_only_its_label():
    x,y,z = [observer(k) for k in ('history','scramble','flat')]
    for m in (x,y,z):
        m.counts[1] = 200.
        m.start(np.zeros(5))
        np.testing.assert_allclose(m.weight.sum(),1.)
    assert x.weight.argmax()==1 and y.weight.argmax()==6
    np.testing.assert_allclose(z.weight,np.full_like(z.weight,1./len(z.weight)))
