from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual.bounce_alignment import Alignment, correction


def example():
    rng = np.random.default_rng(823)
    learned = rng.normal(size=(9,6))
    table = rng.normal(size=(9,6))
    table[::2] = learned[::2]
    weights = np.array([.1,.3,.5,.8])
    bank = table.copy()
    bank[1::2] += weights[:,None]*(learned-table)[1::2]
    stride = rng.uniform(.03,.1,5)
    start = rng.normal(size=(5,5))
    state = rng.normal(size=(5,5))
    model = SimpleNamespace(gram=np.zeros((9,8,8)),state=state)
    motor = SimpleNamespace(model=model,prior=table[1::2].copy(),original=lambda h:learned[h-1],
                            weights=lambda:weights,stride=stride,start=start)
    def read(coef,x,goal,velocity,remaining):
        t = np.clip(remaining,2.,9.)
        lo = int(t)-1
        hi = min(lo+1,8)
        c = coef[lo]+(coef[hi]-coef[lo])*(t-1-lo)
        aim = goal+(t-remaining)*velocity
        return c@np.vstack(((aim-x[0])/(stride*t),velocity/stride,x[1:]))
    model.command = lambda *args:read(bank,state,*args)
    return motor,read,table,bank


@pytest.mark.parametrize("remaining",[-.7,2.,2.33,3.,3.91,6.5,7.99,8.75,9.,10.1])
def test_correction_exactly_decomposes_interpolated_even_horizon(remaining):
    motor,read,table,bank = example()
    args = np.arange(5)/50,np.arange(5)/3,remaining
    delta = correction(motor,*args)
    for i,state in enumerate((motor.model.state,motor.start)):
        np.testing.assert_allclose(delta[i],read(bank,state,*args)-read(table,state,*args),atol=1.e-12)


@pytest.mark.parametrize("mode",["audit","send","aligned"])
def test_audit_preserves_output_and_only_learned_term_can_change(mode):
    motor,read,table,bank = example()
    bus = SimpleNamespace(tick=3)
    args = np.ones(5),np.zeros(5),4.1
    original = motor.model.command(*args)
    base = read(table,motor.model.state,*args)
    observer = Alignment(motor,bus,mode)
    first = motor.model.command(*args)
    bus.tick += 1
    second = motor.model.command(*args)
    if mode=="audit":
        np.testing.assert_array_equal(first,original)
    else:
        np.testing.assert_allclose(first,base)
    expected = base+read(bank,motor.start,*args)-read(table,motor.start,*args)
    np.testing.assert_allclose(second,expected if mode=="aligned" else original)
    assert observer.summary()["send"]["calls"]==observer.summary()["internal"]["calls"]==1
    motor.start = None
    np.testing.assert_array_equal(motor.model.command(*args),original)
