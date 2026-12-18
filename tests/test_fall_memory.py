import numpy as np
import pytest
from scripts.continual import fall_memory, force_partition, rate_overflow, encoder_brake


def path(a):
    for i in range(14):
        t = i/30
        yield 2*i, np.array([t,0.,1.-.1*t+.5*a*t*t,1.,0.,-.1+a*t])


def test_cold_ballistic_model_uses_camera_curvature():
    model = fall_memory.Fall()
    for t,x in path(-6.):
        result = model.update(t,x,0.)
        if t<8:
            assert model.n==0 and model.acceleration==0.
        else:
            assert model.acceleration==pytest.approx(-6.)
            when,at,v = result
            expected = (-.1+np.sqrt(.01+12))/6.
            assert when==pytest.approx(expected*60)
            np.testing.assert_allclose(at,[expected,0.])
            assert v[2]==pytest.approx(-.1-6*expected)
    assert model.n==10
    model.observe(30,x)
    assert len(model.recent)==1
    x[5] += 1.
    model.observe(32,x)
    assert len(model.recent)==1 and model.n==10


def test_linear_fallback_and_frozen_observation():
    m = fall_memory.Fall([],False)
    for t,x in path(0.):
        result = m.update(t,x,.95)
    assert result[0]==pytest.approx(30)
    assert m.n==0


def test_learn_field_without_earth_gravity_or_shared_writes():
    models = force_partition.Field(),force_partition.Field(False)
    for model in models:
        for t,x in path(-4.1):
            model.observe(t,x)
        assert model.acceleration==pytest.approx(-4.1,abs=1.e-4)
    before = models[0].parameters.copy()
    cold,frozen,online = [force_partition.initialize(role,models) for role in ('cold','frozen','online')]
    assert cold.acceleration==0.
    for m in (frozen,online):
        for t,x in path(-7.):
            m.observe(t,x)
    np.testing.assert_array_equal(before,models[0].parameters)
    np.testing.assert_allclose(before,frozen.parameters)
    assert online.acceleration<frozen.acceleration
    before = online.parameters.copy()
    for t in range(0,90,2):
        online.observe(t,np.zeros(6))
    np.testing.assert_array_equal(online.parameters,before)


def test_spreading_keeps_integral_when_capacity_suffices():
    raw = np.zeros((46,5))
    raw[:8,3] = -1.1
    _,d,flag = rate_overflow.overflow(raw,23)
    assert flag and d[3]==pytest.approx(-2.4)
    u = rate_overflow.redistribute(raw,23)
    assert np.abs(u).max()<=.8
    for variant in u[1:3]:
        np.testing.assert_allclose(variant.sum(0),raw.sum(0))
        np.testing.assert_array_equal(variant[19:],raw[19:])
    assert u[3,:,3].sum()>u[0,:,3].sum()


def test_encoder_brake_preserves_prefix_and_terminal_rates():
    u = np.zeros((46,5))
    u[:18,3] = -.8
    u[18:,3] = .1
    q = np.zeros((5,5))
    q[:,3] = np.arange(4,-1,-1)*.02
    variants = encoder_brake.brake(u,20,np.array([0.,0.,0.,-2.,0.]),q,np.zeros(5),np.full(5,.08))
    assert (variants[:,:10]==u[:10]).all() and (variants[:,16:]==u[16:]).all()
    assert (variants[2,10:16,3]>variants[1,10:16,3]).all()
    assert (variants[1,10:16,3]>u[10:16,3]).all()
    np.testing.assert_array_equal(variants[3],u)


def test_triangulations_respect_gaps_and_new_games():
    from scripts.continual.unfiltered_field import sequences
    from scripts.continual.unfiltered_field_score import forecast_error
    data = np.array([[i/60,*x[:3]] for i,x in path(-5.3)])
    assert forecast_error(data,-5.3)['mm']<1.e-9
    assert forecast_error(data,0.)['mm']>1.
    data[2,1:]=np.nan
    packets = list(sequences(np.vstack([data,data[:2]])))
    assert [p[0] if p is not None else None for p in packets]==[None,2,*range(8,28,2),None,2]
    with pytest.raises(ValueError):
        list(sequences(np.zeros((2,12))))
