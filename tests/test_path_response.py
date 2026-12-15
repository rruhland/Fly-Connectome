import numpy as np
from scripts.continual import path_response as skill,path_correction as job,correction_transfer as trial
from scripts.continual import correction_transfer_score as scoring


def test_dropped_encoders_and_fractional_schedule():
    q = np.arange(20,dtype=float).reshape(4,5)
    q[-1] = np.nan
    np.testing.assert_array_equal(skill.interpolate(q,2.),q[2])
    np.testing.assert_array_equal(skill.interpolate(q,1.25),q[1]+1.25)
    m = skill.Response()
    m.observe(np.ones((5,3)),skill.interpolate(q,2.5))
    assert m.n==0


def test_ridge_updates_match_batch_and_invalidate_cache():
    rng = np.random.default_rng(231)
    x = rng.normal(size=(30,5,6))
    y = rng.normal(size=(30,5))
    m = skill.Response()
    for a,b in zip(x,y):
        m.observe(a,b)
        m.predict(a)
    for k in range(5):
        a = x[:,k]
        coef = np.linalg.solve(a.T@a+2*np.eye(6),a.T@y[:,k])
        np.testing.assert_allclose(m.predict(x)[:,k],a@coef,atol=1.e-12)


def test_matched_offsets_and_bounds():
    rng = np.random.default_rng(232)
    for scale in [0.,.02,1.]:
        d,e,u,v = rng.normal(size=(4,5))
        choices = job.offsets(d,e*scale,u,v)
        np.testing.assert_array_equal(choices[0],d)
        np.testing.assert_allclose(np.linalg.norm(choices[1:]-d,axis=1),
                                   min(.12,.8*np.linalg.norm(e)*scale))
        if scale:
            assert (choices[1]-d)@e<0


def test_stream_updates_use_own_encoder_only_and_reset_boundary():
    # Synthetic demonstration with a nonzero offset on five joints.
    stream = trial.Stream(skill.Response())
    r = dict(r=np.zeros((42,5)),t=.4,initial=np.zeros(10),source=np.zeros(5))
    limits = np.array([[.09]*5,[-1.]*5,[1.]*5])
    def issue(launch):
        return stream.issue(r,0.,np.full(5,.02),r['initial'],limits,launch)
    u,goals,n = issue(1)
    np.testing.assert_array_equal(n,0)
    np.testing.assert_allclose(goals,.02)
    q = np.zeros((5,47,5))
    q[0] = .04
    q[-1] = np.nan
    writes = stream.update(q,np.array([True,True,False,False,True]),40)
    np.testing.assert_array_equal(writes,[1,1,0,1,0])
    _,g,n = issue(1)
    assert np.all(g[0]<.02) and np.all(g[1]>.02) and np.all(g[3]>.02)
    np.testing.assert_allclose(g[[2,4]],.02)
    _,g2,n2 = issue(2)
    np.testing.assert_array_equal(n2,[1,0,0,1,0])
    np.testing.assert_array_equal(g2[0],g[0])
    np.testing.assert_allclose(g2[1],.02)


def test_reconstruct_recorded_trials_and_check_replication():
    r = scoring.report()
    assert r['verdict']==dict(first=True,practice=False,online=False)
    assert not r['unique']
    assert r['live']['online']['writes']==51
    assert r['live']['online']['moved']==50
    for name in ['online','wins','faults','reset']:
        for k in ('legal','stable'):
            assert r['live'][name][k]==r['live']['frozen'][k]
    assert r['overall']['compensate']['first_legal']['n']==29
    assert r['overall']['original']['first_legal']['n']==27
