import numpy as np
import pytest
from scripts.continual import passive_loss as passive, loss_context as context, loss_retest as active
from scripts.continual import height_slope as slope, shifted_vision as watch


def test_flight_fit_is_invariant_to_height_and_transport_delay():
    for delay in (0.,4.,7.25):
        for h in (.4,1.03):
            def arc(t,v):
                return (t+delay,h+v*(t/60.)-4.905*(t/60.)**2)
            pre = [arc(i,-2.) for i in (-9,-7,-5,-3)]
            post = [arc(i,1.6) for i in (1,3,5)]
            assert passive.ratio(pre,post)==pytest.approx(.8)
            assert passive.ratio(pre[:2],post) is None


def test_read_once_ignores_mixed_reversal_packet():
    m = passive.Read()
    for t in range(-9,6,2):
        v = -2. if t<0 else 1.6
        x = np.array([0.,0.,1.+v*t/60.-4.905*(t/60.)**2,0.,0.,v])
        if t==-1:
            x[2] = 1.2
        if t<5:
            assert m.value is None
        m.step(t,x)
    assert m.value==pytest.approx(.8)
    m.step(7,np.zeros(6))
    assert m.written==5 and m.first==1 and m.value==pytest.approx(.8)


def test_table_spread_controls_responsibility():
    a,w = context.blend('mixture',.9,.88,.05)
    b,v = context.blend('mixture',.9,.76,.05)
    assert .76<b<a<.9 and 0<w<v<1
    assert context.blend('table',.9,.67,.05)[0]==.9
    assert active.blend('half',.9,.75,.05)[0]==pytest.approx(.825)
    assert active.blend('reverse',.9,.75,.05)[0]==pytest.approx(.975)
    with pytest.raises(ValueError):
        context.blend('half',.9,.8,0.)


def test_matching_releases_change_only_contact_damping():
    for i in range(4):
        r,a,(p,(params,d)) = passive.condition(i)
        s,b,(q,(other,e)) = passive.condition(i+4)
        assert (r,a,p,d)==(s,b,q,e)
        assert [k for k in params if params[k]!=other[k]]==['damping']


def test_late_change_preserves_issued_commands_and_integral():
    rng = np.random.default_rng(571)
    u = rng.uniform(-.2,.2,(46,5))
    d = rng.uniform(-.01,.01,u.shape)
    out = slope.apply(u,d,14,27.)
    np.testing.assert_array_equal(out[:14],u[:14])
    np.testing.assert_allclose(out.sum(0),(u+d).sum(0))
    np.testing.assert_array_equal(slope.apply(u,d,28,27.),u)


def test_height_measurement_uses_only_the_decision_prefix():
    seq = [[0.,.05-.06*i,.9,0.,-4.,v] for i,v in enumerate((-2.,-2.,-1.,.8,1.,1.,.8,.7,.5))]
    a = watch.read(seq)
    assert a and a['read']==7
    assert a==watch.read(seq[:8]+[None])
    assert watch.read(seq[:7]) is None
