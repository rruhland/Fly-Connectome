import numpy as np

from scripts.experimental.tt608_timing_window import retime
from scripts.experimental.tt608_report import contrast


def test_warp_respects_rate_and_attains_phase_throughout_the_strike():
    tape = np.random.default_rng(608).uniform(-.8,.8,(40,6))
    start = np.zeros(6)
    stride = np.full(6,.1)
    for phase in (-1,0,1):
        shifted = retime(tape,phase,start,stride,np.full(6,-1.),np.ones(6))
        assert np.max(np.abs(shifted))<=.80000001
        np.testing.assert_allclose(shifted.cumsum(0)[7:],tape.cumsum(0)[7+phase:],atol=1e-12)


def test_infeasible_advance_is_unscored():
    tape = np.full((40,6),.8)
    assert retime(tape,1,np.zeros(6),np.ones(6),-np.ones(6),np.full(6,50.)) is None
    rows = [dict(stable=k,legal=y,stock=0,offers=n) for k,y,n in
            [(None,0,4),(True,1,1),(True,2,4),(False,1,2)]]
    result = contrast(rows)
    assert result["stable"]["laws"]==2 and result["delta"]==.25
