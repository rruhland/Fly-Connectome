import numpy as np

from scripts.continual import ready_response_score as replay, feedback_state_score as state


def test_activation_uses_only_observed_motion():
    rng=np.random.default_rng(902)
    q,u=rng.normal(size=(2,20,3))
    def predictions(q,u):
        return state.predict(q,u,state.banks([]))
    original=predictions(q,u)
    q[8:]+=5.
    u[8:]-=7.
    changed=predictions(q,u)
    for key,seq in original.items():
        np.testing.assert_array_equal(changed[key][:8],seq[:8])


def test_initial_command_fit_and_previous_motion_have_equivalent_priors():
    u=np.arange(18.).reshape((6,3))
    q=np.zeros_like(u)
    a=state.Model()
    b=state.Model(False)
    for x,y in zip(q,u,strict=True):
        np.testing.assert_allclose(a.step(x,y,False),b.step(x,y,False))
    a.train(q,u)
    gram=a.gram.copy()
    a.begin()
    assert not a.commands.any() and a.last is None
    np.testing.assert_array_equal(a.gram,gram)


def test_cold_keeps_learning_and_locked_stops():
    d=replay.audit.load(replay.ROOT/'results.json',set())
    assert replay.grade(d['groups'],d['waits'])['checks']==d['checks']
    assert not d['passed']
    for role in replay.ROLES:
        assert len(d['groups'][role])==12
        assert sum(r['updated'] for r in d['groups'][role])==(0 if role=='locked' else 10)
        assert len(d['waits'][role])==4
        assert not any(r['allowed'] or r['wrote'] for r in d['waits'][role])
    assert d['effects']['cold']['pair_wins']==d['effects']['cold']['pair_losses']==1


def test_real_step_comparisons_do_not_hide_losses():
    d=state.audit.load(state.ROOT/'results.json',set())
    for mode,r in d['real'].items():
        assert [x['uid'] for x in r['rows']]==list(range(51,59))
        assert state.grade(r['rows'])['improvements']==r['improvements']
        assert not r['representation']
        assert r['continued']==(mode=='previous')
        for row in r['rows']:
            y=np.array(row['observed'])
            for k,p in row['forecasts'].items():
                err=abs(np.array(p)-y)
                scores=row['metrics']
                np.testing.assert_allclose(scores['all']['results'][k]['mae'],err.mean())
                np.testing.assert_allclose(scores['holds']['results'][k]['mae'],err[row['held']].mean())
