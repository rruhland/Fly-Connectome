import numpy as np
from scripts.continual import image_delay as skill


def test_preserves_phase_after_repayment_without_clipping():
    u = np.random.default_rng(425).uniform(-.03,.03,(46,5))
    np.testing.assert_array_equal(skill.repay(u,25.,0),u)
    for a in (3,6):
        actual = np.cumsum(skill.repay(u,25.,a),axis=0)
        np.testing.assert_allclose(actual[15-a:46-a],u.cumsum(0)[15:])
        np.testing.assert_allclose(actual[-1],u.sum(0))


def test_holds_until_packet():
    limits = np.array([np.full(5,.08),np.full(5,-2.),np.full(5,2.)])
    rates = skill.commands(np.array([0.,1.,.4]),np.full((46,5),.05),np.zeros(5),limits)
    assert rates.shape==(9,46,5)
    for j,d in enumerate(skill.AGES):
        assert not rates[3*j:3*j+3,:d].any()
        np.testing.assert_array_equal(rates[3*j:3*j+3,d:],rates[:3,:46-d])
