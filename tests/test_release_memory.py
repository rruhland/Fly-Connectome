import json
import numpy as np

from scripts.continual import release_memory as job


def test_incremental_ridge_and_independent_copy():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(17,7))
    y = rng.choice([-1.,1.],size=17)
    m = job.Learner(7)
    other = m.clone()
    for a,b in zip(x,y):
        m.update(a,b)
    np.testing.assert_allclose(m.mean,np.linalg.solve(x.T@x+np.eye(7),x.T@y))
    np.testing.assert_allclose(other.cov,np.eye(7))
    assert not other.mean.any()


def test_source_weights_and_assisted_exclusion():
    practice = job.inputs(job.scenes.panel.ROOT,[])
    target = job.inputs(job.scenes.ROOT,[])
    assert not {r['seed'] for r in practice}&{r['seed'] for r in target}
    m = {k:job.fit(practice,'local' if k=='rotated' else k,k=='rotated') for k in job.MODES[:4]}
    d = json.loads((job.ROOT/'results.json').read_bytes())
    for k,model in m.items():
        np.testing.assert_allclose(model.mean,d['weights'][k])
    rows,lessons = job.play(m,target)
    assert lessons==d['groups_with_lesson']
    assert all(('example' not in r['scores'])==(r['kind']=='gravity') for r in rows)
    for k in job.MODES[:4]:
        assert job.report(rows,k)==d['stats']['prior'][k]['only']
