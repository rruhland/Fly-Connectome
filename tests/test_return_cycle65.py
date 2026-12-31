import numpy as np
import pytest

from scripts.continual import return_cycle65_screen as screen
from scripts.continual.return_cycle65_screen import control,bank,train


def test_first_movements_new_grades_and_exact_reissue():
    train.verify()
    draw=bank.generate(6932,2,5)
    w=screen.read()["carry"]
    targets={}
    for k in bank.MODES:
        r,trace,saved=bank.run(draw,w,k,True)
        targets[k]=trace
        assert screen.replay(w,k,trace[0],saved[0])>0
        np.testing.assert_array_equal(r,bank.run(draw,w,k))
        if k in ("frozen","reset"):
            assert not saved.any()
    np.testing.assert_array_equal(targets["carry"][0,:,0],targets["reset"][0,:,0])


def test_observation_delay_and_causality():
    skill=control.Skill([0]*bank.W)
    a=skill.start()
    def read(h=.12,fresh=True):
        return a.read(*[[0]*3 for _ in range(4)],h,.1,.02,0.,fresh)
    for _ in range(4):
        assert read()==[0,0,0]
    assert skill.n==0
    read(fresh=False)
    assert skill.n==0
    read(.18)
    assert skill.n==1
    v=skill.save()
    skill.restore(v)
    assert skill.save()==v
    skill.start()
    assert skill.save()==v
    with pytest.raises(ValueError):
        skill.restore(v[:-1])
    with pytest.raises(ValueError):
        read(float("nan"))


def test_held_run_does_not_fit_an_unsupported_initialization():
    from dataclasses import replace
    z=bank.generate(6381,2,2)
    fake=z.params.copy()
    fake[...,106]=1
    with pytest.raises(ValueError):
        bank.run(replace(z,params=fake),np.zeros(bank.W))
    with pytest.raises(ValueError):
        bank.run(z,np.zeros(bank.W-1))
    with pytest.raises(ValueError):
        bank.run(z,np.full(bank.W,np.nan))


def test_rate_and_stop_invariants():
    rng=np.random.default_rng(496)
    skill=control.Skill(rng.normal(0.,3.,bank.W))
    a=skill.start()
    ref=np.zeros(3)
    previous=np.zeros(3)
    for _ in range(500):
        r=np.array(a.read(ref,previous,ref,previous,rng.uniform(.02,.3),
                          rng.normal(),rng.uniform(-.16,.16),rng.normal(),True))
        assert abs(r-previous).max()<=4 and abs(r).max()<=8
        ref+=r
        previous=r
        assert abs(ref).max()<=34
        assert abs(ref+np.sign(r)*np.maximum(0.,abs(r)-4.)).max()<=34
