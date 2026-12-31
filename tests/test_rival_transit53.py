import numpy as np

from scripts.continual import rival_transit53 as m, rival_transit53_play as play


def incoming(sign=1.):
    f=np.array([.25*sign,.89,.4,.12*sign,-3.65,.28])
    x=[np.array([.2*sign,.11-.08*i,1.12-.012*i,.12*sign,-4.4,-.84]) for i in range(5)]
    return f,x


def test_camera_deadline():
    f,x=incoming()
    e=m.Episode(m.Readout(),f)
    assert all(e.read(v) is None for v in x[:4])
    y=e.read(x[-1])
    assert y is not None and not e.model.n
    pred=y.copy()
    assert e.read(None) is None
    final=[.23,-1.21,.92,.13,-3.6,1.12]
    e.read(final)
    assert e.model.n==1
    assert not np.array_equal(e.model.predict(e.key),pred)
    e.read(final)
    assert e.model.n==1
    np.testing.assert_array_equal(y,pred)


def test_unobserved_packets_and_frozen():
    f,x=incoming()
    static=m.Readout()
    e=m.Episode(static,f,False)
    for v in x:
        e.read(v)
    e.read([.2,-1.2,.9,0.,-3.,1.])
    assert e.target is not None and not static.n
    assert m.glimpse(f,x[:3]) is None
    assert m.glimpse(f,x[:4]+[None]) is None
    assert m.teacher(18,[.1,-1.2,.95,0.,2.,1.]) is None


def test_shared_left_right_keys():
    a=m.glimpse(*incoming())
    b=m.glimpse(*incoming(-1))
    np.testing.assert_array_equal(a[2],b[2])
    model=m.Readout()
    model.learn(a,a[0]+.01)
    np.testing.assert_allclose(model.predict(a)*b[1],model.predict(b))


def test_active_and_rejected_corrections():
    f,_=incoming()
    np.testing.assert_array_equal(play.change(f,f+.0001,"warm"),f)
    g=f.copy()
    g[2]+=.04
    np.testing.assert_allclose(play.change(f,g,"warm"),g)
    g[0]=-g[0]
    np.testing.assert_array_equal(play.change(f,g,"warm"),f)
