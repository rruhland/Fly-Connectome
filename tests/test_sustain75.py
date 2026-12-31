"""CL2075. Public observations only in the phase readout."""
import math

import numpy as np
import pytest

from scripts.continual import sustain75 as policy, sustain75_fit as fit


def test_history_writes_only_with_possible_measured_intervals():
    m=policy.Memory()
    for dt in (.11,.47,float("nan")):
        m.observe(dt)
    assert m.save()==[.26,0]
    m.observe(.32)
    assert m.save()==pytest.approx([.293,1])
    m.observe(.23)
    assert m.save()==pytest.approx([.293+.23*(.23-.293),2])


def test_no_progress_from_silent_camera_and_no_bias_with_empty_readout():
    m=policy.Memory()
    p=policy.Phase(np.zeros(fit.W),m,"carry")
    stationary=([0.]*3,)*4
    for j in range(5):
        assert p.read(*stationary,.11+j/30.,.05,(-1)**j,0.,0.,.10,.03,j==0)==[0.]*3
    assert p.min_time<0. and m.count==0
    with pytest.raises(ValueError):
        p.read(*stationary,.3,.04,.4,0.,0.,.31,.03,True)
    with pytest.raises(ValueError):
        p.read(*stationary,.22,.04,.4,0.,0.,.20,.03,True)


@pytest.mark.parametrize("mode",fit.MODES)
def test_agreement_with_training_and_cross_drop_isolation(mode):
    draw=fit.bank.generate(2075000,3,3,.28)
    w=np.random.default_rng(7526).normal(size=fit.W)
    y,tapes=fit.play(draw,w,mode,True)
    for episodes in tapes[0]:
        m=policy.Memory()
        for traces in episodes:
            brain=policy.Phase(w,m,mode)
            for j,row in enumerate(traces):
                if not row[0]:
                    continue
                assert row[18]+.00481<=j/30.
                issued=brain.read(row[12:15],row[15:18],row[6:9],row[9:12],j/30.,
                                  *row[2:6],*row[18:20],bool(row[1]))
                assert issued==row[20:23].tolist()
                assert brain.memory.save()==row[23:25].tolist()
                assert math.isclose(brain.phase,row[25],abs_tol=1.e-10)
                assert math.isclose(brain.min_time,row[26],abs_tol=1.e-10)
        if mode in ("reset","frozen"):
            assert m.save()==[.26,0]
    if mode=="carry":
        assert np.any(tapes[...,24]>0)
        np.testing.assert_array_equal(y[:,:,0],fit.play(draw,w,"reset")[:,:,0])


def test_invalid_training_inputs_rejected():
    draw=fit.bank.generate(2075000,2,2)
    with pytest.raises(ValueError):
        fit.play(draw,np.zeros(fit.W-1))
    draw.params[0,0,110]=1.
    with pytest.raises(ValueError):
        fit.play(draw,np.zeros(fit.W))


def test_braking_credit_is_feasible_on_next_read():
    for q in range(-34,35):
        for rate in range(-8,9):
            if not -policy.brake(34+q)<=rate<=policy.brake(34-q):
                continue
            following=q+rate
            assert -34<=following<=34
            assert max(rate-4,-policy.brake(34+following))<=min(rate+4,policy.brake(34-following))


def test_unavailable_mark_cannot_change_action_or_memory():
    draw=fit.bank.generate(2075000,2,2)
    w=np.random.default_rng(75).normal(size=fit.W)
    # No receipt before the end of processing. Force such a mark on each read.
    draw.evidence[...,1]=np.arange(fit.bank.STEPS)/30.-.002
    scores,records=fit.play(draw,w,"carry",True)
    assert not records[...,0].any()
    assert not records[...,20:23].any()
    assert not records[...,24].any()
    assert (scores[...,13]==fit.bank.STEPS).all()


def test_reset_forgets_carry_before_issuing():
    trained=policy.Memory()
    trained.observe(.35)
    w=np.zeros(fit.W)
    w[4+6]=.5
    zero=([0.]*3,)*4
    obs=(*zero,.09,.065,-1.,0.,0.,.08,.032,True)
    assert policy.Phase(w,trained,"carry").read(*obs)[0]>0
    assert policy.Phase(w,trained,"reverse").read(*obs)[0]<0
    assert policy.Phase(w,trained,"reset").read(*obs)[0]==0
    assert trained.count==1
