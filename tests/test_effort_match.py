from types import SimpleNamespace
import numpy as np
from scripts.continual import effort_match as job,effort_match_score as score


def test_matching_energy_on_the_same_inputs():
    x = np.array([1.2,1.9,2.1,2.2])
    fit = dict(mean=x.mean(),rms=score.rms(x))
    for k in ('half','reflect','constant'):
        y = [job.speed(k,v,x[0],fit) for v in x]
        np.testing.assert_allclose(score.rms(y),fit['rms'])
    assert job.speed('first',2.,1.2,None)==1.2


def test_replace_only_the_axial_projection_and_restore_state():
    p = SimpleNamespace(tick=0,cue=np.array([[3.,4.,-2.]]),axis=np.array([0.,0.,1.]))
    original = p.cue
    p.read = lambda q:p.cue.copy()
    job.install(p,'constant',dict(rms=1.5))
    np.testing.assert_array_equal(p.read(None),[[3.,4.,-1.5]])
    assert p.cue is original


def test_consistency_across_heights_matters():
    rows = [{k:dict(flights=5 if k=='half' else 3) for k in job.ROLES} for _ in range(4)]
    assert score.summarize(rows)['passed']
    for r in rows[::2]:
        r['reflect']['flights'] = 5
    assert not score.summarize(rows)['passed']
