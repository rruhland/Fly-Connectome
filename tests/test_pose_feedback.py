import numpy as np
from scripts.continual import pose_feedback as p,pose_feedback_score as s


def test_censor_unplayed_measurements_and_stress_labels():
    class Arm:
        def pose(self,q):
            return np.column_stack([q,np.ones(len(q))])
    with np.load(p.sources()[1]) as f:
        d = p.prepare(Arm(),f)
    order = np.unique(d['index'])
    for role in ('carry','wins','failures'):
        def replay(x):
            model = p.Learner(x['x'].shape[1])
            selected,_ = p.play(model,x,order,role)
            return selected,model.coef
        chosen,coef = replay(d)
        bad = ~np.isin(np.arange(len(d['index'])),chosen)
        changed = dict(d,win=d['win']^bad,stress=~d['stress'],measured=d['measured'].copy())
        changed['measured'][bad] = np.nan
        actual,result = replay(changed)
        np.testing.assert_array_equal(actual,chosen)
        np.testing.assert_array_equal(result,coef)
        assert np.isfinite(result).all()


def test_whole_launch_groups_preserve_order():
    launch = np.array([1,2,3,1,3,2])
    ix = p.schedule(np.arange(6),launch,np.random.default_rng(24))
    assert len(np.unique(ix))==6
    assert np.all(launch[ix[::2]]==launch[ix[1::2]])
    assert np.all(ix[::2]<ix[1::2])


def test_controls_and_gates():
    r = s.report()
    assert r==p._read(p.ROOT/'results.json')
    assert not r['award_gate'] and not r['prediction_gate']
    assert r['stable']['beats_frozen']==6
    for k in ('stable','legal'):
        m = r[k]['mean']
        np.testing.assert_allclose(np.array(m['later'])+m['added']-m['lost'],m['later'][0])
