"""Separate prediction of the next arrival from an improvement in play."""
import json
from pathlib import Path
import numpy as np
import pytest
from scripts.continual import drift_read136_screen as screen
from scripts.continual.drift_read136 import Context,Flow,condition


def test_motion_window_excludes_initial_and_later_samples():
    a=Flow()
    a.add(.000,-1.)
    a.add(.060,.9)
    assert a.estimate() is None
    a.add(.135,-.2)
    a.add(.140,.7)
    assert a.estimate()==pytest.approx(.15)
    with pytest.raises(ValueError):
        a.add(.14,.1)
    with pytest.raises(ValueError):
        a.add(float("nan"),.2)


def test_causal_memory_and_both_signs():
    a=Context()
    w=np.arange(120.)
    assert condition(w,a.read())==w[:48].tolist()
    a.add(None)
    assert a.save()==[0.,0]
    a.add(.10)
    a.add(.24)
    np.testing.assert_allclose(condition(w,a.read()),w[:48]+w[72:])
    for _ in range(6):
        a.add(-.4)
    assert a.read()==-1.5
    b=Context()
    b.restore(a.save())
    assert b.read()==a.read()
    with pytest.raises(ValueError):
        b.restore([.7,1])
    with pytest.raises(ValueError):
        condition(w,2.)


def test_reissue_multiple_episodes_with_separate_physics():
    w,decision,_=screen.app.load(set())
    assert not decision["extend"]
    d=screen.app.draw(screen.SEED+100,8,3,True)
    assert screen.verify(d,screen.models(w)[:2],"carry")>0


def test_no_first_attempt_advantage_and_future_evidence_is_held_out():
    r=json.loads(screen.REPORT.read_bytes())
    assert r["pins"]==screen.delivery.pins(map(Path,r["pins"]))
    with np.load(screen.SCORE,allow_pickle=False) as f:
        h=f["history"]
        assert h.shape==(384,6,6)
        assert np.all(h[:,0,0:2]==0.)
        assert screen.compare(h)==r["groups"]["all"]["evidence"]
        assert np.array_equal(f["scores"][0,:,0],f["scores"][1,:,0])
        assert np.any(f["scores"][0,:,1:]!=f["scores"][1,:,1:])
