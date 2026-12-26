import numpy as np
import pytest

from scripts.continual import flight_switch as run
from scripts.continual.flight_switch_score import compare, mechanical


def test_repeated_reversed_then_restored():
    for g in range(4):
        shots = [run.launch(run.FIRST+9*g+i) for i in range(6)]
        expected = np.array([-1,-1,1,1,-1,-1])*(1 if g<2 else -1)
        np.testing.assert_equal(np.sign([v for v,w in shots]),expected)
        np.testing.assert_equal(np.sign([w[0] for v,w in shots]),expected)


def test_material_calibration_and_mechanism():
    settings = run.law.calibration('both',.62,2.,0.)
    assert run.material.apparent(settings,2.,0.)==pytest.approx(.62)
    assert run.material.apparent(settings,1.,0.)>.62
    assert run.material.apparent(settings,2.,.050)<.62
    for law in run.PANELS:
        with run.physics(law, []):
            assert run.sliding_drop.BASE.move.__name__=='move'


def test_incorrect_recorded_impulse_is_rejected():
    records = [dict(time=1., radius=0., closing=2., coefficient=.62, impulse=3.24)]
    rows = [dict(contacts=[dict(time=1.,radius=0.)])]
    for law in run.PANELS:
        assert mechanical(law,rows,records)['n']==1
        with pytest.raises(AssertionError):
            mechanical(law,rows,[dict(records[0],impulse=3.3)])


def test_single_group_gain_is_not_a_transfer():
    def stats(x):
        return dict(setups=x, hits=sum(x),runs=x,held=0,movement=dict(measured=dict(fast=0)))
    a = compare(dict(plus=stats([1,2,1,1]),zero=stats([1,1,1,1]),minus=stats([1,1,0,1])))
    assert a['net']==1 and a['without_best']==0
