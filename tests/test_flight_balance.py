import json
import numpy as np
import pytest
from scripts.continual import flight_balance as fit


def test_lesson_is_finite_and_holds_on_missing():
    assert fit.remember(.4,None)==.4
    assert fit.remember(-1,{'rise_mm':100})==.5
    assert fit.remember(0,{'rise_mm':500})==1.5
    with pytest.raises(ValueError):
        fit.remember(0,{'rise_mm':float('nan')})


def test_controls_change_only_intended_feature():
    w = np.arange(fit.WIDTH)+1.
    base,trained,none,opposite,blind,common = fit.controls(w).reshape(6,2,4,4)
    assert not base.any() and not none[:,:,3].any() and not common[1].any()
    assert not blind[:,:,2].any()
    np.testing.assert_array_equal(trained+opposite,2*none)
    np.testing.assert_array_equal(trained[0],common[0])


def test_replay_counts_and_no_use_of_current_rise():
    info = json.loads(fit.FIT.read_text())
    assert info['proof']['branches']==192 and info['proof']['worst']<1e-7
    for part in info['results'].values():
        assert fit.summarize(np.array(part['details']))==part['summary']
        prior = 0
        for i,(_,_,memory,arc) in enumerate(part['keys']):
            assert memory==(0 if i%8==0 else prior)
            prior = fit.remember(memory,arc)
    assert not info['results']['screen']['summary']['advance']
