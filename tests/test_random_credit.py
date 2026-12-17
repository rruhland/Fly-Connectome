import numpy as np
from scripts.continual import random_credit_score as score
from scripts.continual.random_credit import Policy,perturb,draw,train,key


def test_symmetric_support_and_prefix():
    rng = np.random.default_rng(410)
    u = np.clip(rng.normal(size=(46,5)),-.8,.8)
    a,z = draw(rng),draw(rng)
    pos,w = perturb(u,a,z)
    neg,v = perturb(u,a,-z)
    center,_ = perturb(u,a,np.zeros(10))
    np.testing.assert_allclose((pos+neg)/2,center,atol=1.e-15)
    np.testing.assert_array_equal(v,w)
    np.testing.assert_array_equal(pos[abs(u)==.8],u[abs(u)==.8])
    np.testing.assert_array_equal(neg[16:],u[16:])
    assert abs(pos).max()<=.8 and abs(neg).max()<=.8


def test_reward_only_and_opposite_sign():
    d = score._read(score.ROOT/'case-0.json.gz')
    rows = [{k:r[k] for k in ('i','query','draw','before','fraction','legal')} for r in d['rows']]
    models = train(rows)
    np.testing.assert_array_equal(models['learn'].b,-models['reverse'].b)
    assert models['zero'].count==0
    x = key(rows[0]['query'])
    fresh = Policy()
    np.testing.assert_array_equal(fresh.read(x),rows[0]['before'])
    assert models['learn'].count==81
    assert 0<models['one'].count<models['half'].count<81


def test_held_shots_and_recomputed_contrasts():
    d = score._read(score.ROOT/'results.json')
    assert all(score.digest(k)==v for k,v in d['pins'].items())
    assert score.assess(d['groups'])==d['decision']
    data = [score._read(score.ROOT/f'case-{i}.json.gz') for i in range(2)]
    for batch in data:
        assert all(score.digest(k)==v for k,v in batch['pins'].items())
    assert not {r['id'] for r in data[0]['rows']}&{r['id'] for r in data[1]['rows']}
    assert score.stats(data[1]['rows'])==d['groups']['all']
