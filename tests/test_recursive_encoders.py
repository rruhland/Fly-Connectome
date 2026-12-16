from copy import deepcopy
import numpy as np
from scripts.continual import recursive_encoders as model,recursive_encoders_score as score


def test_update_is_after_prediction_and_equals_batch_solution():
    m = model.Memory()
    rng = np.random.default_rng(378)
    features,labels = [],[]
    for _ in range(40):
        q,v,u,e,z = rng.normal(size=(5,5))*.02
        x = model.features(q,v,e,u,True)
        features.append(x)
        labels.append((z-.4*v-.5*e-.15*u)/.04)
        expected = m.step(q,v,q+e,u)
        np.testing.assert_array_equal(m.step(q,v,q+e,u,z),expected)
    for j in range(5):
        X = np.stack(features)[:,j]
        y = np.stack(labels)[:,j]
        np.testing.assert_allclose(m.coef[j],np.linalg.solve(np.eye(X.shape[1])+X.T@X,X.T@y),atol=1.e-10)


def test_conditioned_forecasts_ignore_future_encoders():
    rng = np.random.default_rng(378)
    q,ref = rng.normal(size=(2,20,5))*.01
    base = model.Memory()
    base.step(q[0],q[0],ref[0],ref[1]-ref[0],q[1]-q[0])
    before = deepcopy(base)
    first = score.drop(q,ref,base,model.Memory(False))
    q[8:] += .1
    changed = score.drop(q,ref,base,model.Memory(False))
    np.testing.assert_array_equal(base.coef,before.coef)
    for role in first[0]:
        if role!='label':
            np.testing.assert_array_equal(changed[6][role],first[6][role])
    assert first[6]['label']!=changed[6]['label']


def test_holdout_launch_split():
    d = score.trial.phase._read(score.ROOT/'results.json.gz')
    assert all(score.digest(k)==v for k,v in d['pins'].items())
    assert not set(d['launches'])&{r['key'][1] for r in d['table']}
    assert len(d['table'])==12 and len(d['drops'])==4
    assert d['stats']['pool']['early']==score.score(sum([s[:12] for s in d['drops']],[]))
