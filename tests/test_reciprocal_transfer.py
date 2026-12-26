import numpy as np
import pytest

from scripts.continual import reciprocal_transfer as job, reciprocal_transfer_score as score


def test_impulse_precision_and_bounds():
    hi,lo = job.COEFFICIENTS
    assert job.coordinate(hi)==0.
    assert job.coordinate(lo)==1.
    assert job.coordinate(hi+1.)==0.
    assert job.coordinate(lo*.5)==1.
    assert job.coordinate(2./(1./hi+1./lo))==pytest.approx(.5)
    for v in (0.,-1.,np.inf,np.nan):
        with pytest.raises(ValueError):
            job.coordinate(v)


def test_missing_outcome_and_one_reversal():
    c = job.Response('carry')
    assert c.choose()==0.
    c.observe(job.COEFFICIENTS[1])
    assert c.choose()==pytest.approx(2./3.)
    c.observe(None)
    assert c.choose()==pytest.approx(2./3.)
    c.observe(job.COEFFICIENTS[0])
    assert c.choose()==pytest.approx(2./9.)
    assert c.count==2


def test_previous_policy_controls():
    for label in job.ROLES[1:]:
        prev = job.previous.Response('carry' if label=='hard' else label)
        now = job.Response(label)
        for x in [1.92,1.47,None,1.66,1.79,1.91]:
            prev.observe(x)
            now.observe(x)
            assert now.choose()==prev.choose()
            assert now.p==prev.p


def test_combination_includes_timing():
    x = np.linspace(-.02,.02,11)
    y = x[::-1]
    assert job.combine(x,y,0.) is x
    assert job.combine(x,y,1.) is y
    np.testing.assert_allclose(job.combine(x,y,.5),0.,atol=1.e-17)
    with pytest.raises(ValueError):
        job.combine(x,y,-.01)


def test_independent_batch_check_detects_premature_action():
    rows = [dict(game=i,selected=x) for i,x in enumerate([0.]+[2./3.]*11)]
    rows[0]['ratio'] = job.COEFFICIENTS[1]
    phases = score.verify(rows,'carry')
    np.testing.assert_allclose(phases,[4./9.,2./3.,2./3.])
    rows[0]['selected'] = 2./3.
    with pytest.raises(AssertionError):
        score.verify(rows,'carry')
