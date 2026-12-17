import numpy as np
from scripts.continual import motion_attention_score as score,motion_attention as model


def test_alignment_preserves_integral_and_shortens():
    u = np.zeros((2,46,5))
    u[:,:10] = .1
    v = model.align(u,np.array([20.,10.]),10.)
    np.testing.assert_allclose(v.sum(axis=1),u.sum(axis=1))
    np.testing.assert_allclose(v[0,:5],.2)
    np.testing.assert_allclose(v[0,5:],0.)
    np.testing.assert_allclose(v[1],u[1])


def test_data_and_native_comparisons():
    d = score._read(score.ROOT/'results.json')
    assert all(score.digest(k)==v for k,v in d['pins'].items())
    train = score.fit.load(set())
    ids,keys,u = train
    assert len(set(ids[:,0]))==32 and len(keys[::16])==70
    assert (ids[::16,2]==0).all() and np.all(abs(u)<=.8)
    assert d['passed']==score.assess(d['groups'])
    for i in range(4):
        data = score._read(score.ROOT/f'case-{i}.json.gz')
        assert all(score.digest(k)==v for k,v in data['pins'].items())
        assert not set(r['id'] for r in data['rows'])&set(ids[:,0])
        r = data['rows'][0]
        pred,_ = score.run.issue(train,np.array(r['query']))
        np.testing.assert_array_equal(pred,r['u'][1:])
    for g in d['groups']:
        for group in g.values():
            for v in group.values():
                assert v['legal']-group['teacher']['legal']==len(v['saved'])-len(v['lost'])
                assert v['stable']<=v['legal']<=v['hit']<=v['n']
