import numpy as np
import pytest
from scripts.continual import fault_reissue as job, fault_reissue_score as score


def test_unobserved_cannot_become_synthetic_zero():
    assert job.choices(.6,None,.6)==dict(carry=.6,omit=.6,latest=.6,half=.5)
    with pytest.raises(AssertionError):
        job.choices(.6,None,.4)


def test_omitting_changes_only_last_impulse():
    c = job.source.Response('carry')
    for x in (1.61,1.54,None,1.63):
        c.observe(x)
    before = c.choose()
    c.observe(1.95)
    levels = job.choices(before,dict(ratio=1.95),c.choose())
    assert levels['latest']==0.
    assert levels['carry']==pytest.approx(before/3.)
    assert levels['omit']==before


def test_matching_removes_unequal_duration():
    x = np.random.default_rng(1).normal(size=(10,2,5))
    arms = {k:dict(trajectory=x[:n],steps=n) for k,n in zip(job.ARMS,range(7,11),strict=True)}
    n,d = job.measure(arms,np.ones(6)*.1)
    assert n==7
    assert d['carry']['issued']==d['latest']['issued']
    assert d['omit']['measured']==d['half']['measured']
    assert d['omit']['sha256']!=d['carry']['sha256']


def test_lesson_type_follows_cue_before_result():
    rows = []
    for g in range(3):
        for j in (0,1):
            arms = {k:dict(first=None,legal=(j==0 or k=='carry'),contact=True,
                           measured=dict(turns=1,jerk_speed=3)) for k in job.ARMS}
            rows.append(dict(game=g,id=g+100,leg=j,read={},arms=arms))
    groups,checks = score.analyze(rows)
    assert groups['loss']['n']==2 and groups['win']['n']==3
    assert groups['win']['stats']['carry']['against']['omit']['trimmed']==2
    assert checks==dict(trimmed=True,direct=False,motion=True)
