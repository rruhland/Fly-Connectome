import numpy as np
from scripts.continual import loaded_travel_score as study


def test_same_history_before_deadline():
    rng = np.random.default_rng(185)
    q = rng.normal(size=(5,5))
    t = np.arange(1,6)
    limits = np.array([[.08]*5,[-2.]*5,[2.]*5])
    tape = rng.uniform(-.8,.8,size=(5,8,5))
    x,a = study.model.features(q,q,tape,t,limits)
    for i,n in enumerate(t):
        tape[i,n:] *= -1
    y,b = study.model.features(q,q,tape,t,limits)
    np.testing.assert_array_equal(x,y)
    for k in a:
        np.testing.assert_array_equal(a[k],b[k])


def test_launch_exclusion_and_recount():
    r = study.report()
    orig = study._read(study.ROOT/'results.json')
    for k in ('later','hard','known','control','training'):
        assert r[k]==orig[k]
    assert r['better'] and not r['passed']['all']
    previous = study._read(study.early.ROOT/'results.json')
    assert not set(r['training']['launches'])&{x['launch'] for x in previous['cases'].values()}
