import numpy as np
from scripts.continual import tool_contrast_score as contrast,tool_memory_score as score
from scripts.continual import tool_repeat as repeat, context_recall as context, context_score
from scripts.continual import context_view_score as views,jaw_context_score as jaw


def test_original_mount_contrasts_and_untouched_replication():
    data,train,_ = contrast.load(set())
    extra,_,_ = repeat.load(set())
    assert len(set(train['launch']))==63
    for group in (data,extra):
        for d in group:
            assert d['valid'].all()
            assert abs(d['u']).max()<=.80000001
            assert not set(d['launch']) & set(train['launch'])
    assert not set(data[0]['launch']) & set(extra[0]['launch'])
    assert contrast.report()['advance']


def test_actions_precede_chosen_feedback_and_only_other_launch_can_change():
    _,train,_ = contrast.load(set())
    prior = score.agent.Practice(train['forecast'],train['award'])
    x = np.tile(train['forecast'][0],(4,1))
    launches = np.array([4,4,4,7])
    for mode in ('full','wins','faults','binary','cold','exact'):
        actions = []
        beliefs = []
        for y in (-1,0,1):
            a,_,b = score.stream(prior,mode,x,launches,[0]*4,[1]*4,lambda i,h:y)
            np.testing.assert_allclose(b[:3],1/3.)
            actions.append(a)
            beliefs.append(b[3])
            if mode=='exact':
                assert (a==2).all()
                p = prior.predict(x[0],mode)[2,:,y+1]**3
                np.testing.assert_allclose(b[3],.95*p/p.sum()+.05/3.)
        np.testing.assert_array_equal(np.array(actions)[:,:3],np.full((3,3),actions[0][0]))
        if mode=='wins':
            np.testing.assert_allclose(beliefs[1],1/3.)
        if mode=='faults':
            np.testing.assert_allclose(np.array(beliefs)[[0,2]],1/3.)
        if mode=='binary':
            np.testing.assert_array_equal(beliefs[0],beliefs[2])


def test_appearance_memory_is_local_and_recalled():
    _,train,_ = contrast.load(set())
    prior = score.agent.Practice(train['forecast'],train['award'])
    x = train['forecast'][0]
    for role in ('full','forget'):
        agent = context.Player(prior,role)
        h,p = agent.choose(x,2200)
        agent.record(h,p,1)
        agent.finish()
        first = agent.active.brain.prob.copy()
        assert not np.allclose(first,1/3.)
        agent.choose(x,2600)
        np.testing.assert_allclose(agent.active.brain.prob,1/3.)
        agent.finish()
        agent.choose(x,2210)
        np.testing.assert_allclose(agent.active.brain.prob,first if role=='full' else 1/3.)


def test_historical_action_matrix_and_reversal_reconstruction():
    for f in (score,repeat):
        actual = f.report()
        expected = f._read(f.ROOT/'results.json')
        assert actual['summary']==expected['summary']
        assert actual['carry'] and not actual['retain']
    archive = context_score.report()
    assert not archive['retain']
    for g in archive['summary']:
        assert g['back']['full']['switches']==4
        assert g['fixed']['full']['switches']==0
        assert g['back']['forget']['blocks']==g['back']['reset']['blocks']


def test_angular_features_and_camera_perturbations():
    mask = np.zeros((288,384),bool)
    assert views.blade_shape.features(mask) is None
    assert np.isnan(jaw.features(mask,mask)).all()
    mask[100:145,130:210] = True
    assert np.isfinite(jaw.features(mask,np.zeros_like(mask))[:3]).all()
    assert np.isnan(jaw.features(mask,np.zeros_like(mask))[3])
    a = views.report()
    b = jaw.report()
    assert a['missing']==0 and b['missing']==[0]*4
    for i,p in enumerate(b['scores']['relative']):
        raw = b['scores']['pixels'][i]
        assert sum(d['n'] for d in p.values())==8
        assert sum(d['fp'] for d in p.values())<sum(d['fp'] for d in raw.values())
        assert p['back']['plain']['legal']==a['views']['original']['pixels'][i]['back']['plain']['legal']
