import numpy as np

from scripts.continual import drop_memory_score as score


def test_predict_only_with_completed_movement():
    q = np.arange(30.).reshape(10, 3)*.1
    u = q*.4
    m = [np.zeros((3, 8)).tolist()]
    prior = list(score.predict(m, q, u, 'recall'))
    q[5:] *= -1
    u[4:] *= -1
    changed = list(score.predict(m, q, u, 'recall'))
    for i in range(5):
        np.testing.assert_array_equal(prior[i][0], changed[i][0])
    assert not np.allclose(prior[5][0], changed[5][0])
    np.testing.assert_allclose(prior[0][1], .5)


def test_rebuild_drop_history():
    earlier = score.audit.load(score.prior.ROOT/'results.json', set())
    groups, waits = [{k: earlier[field][k] for k in ('cold', 'generic')} for field in ('groups', 'waits')]
    for role in score.ROLES:
        memory = []
        d = score.audit.load(score.ROOT/f'{role}.json.gz', set())
        groups[role], waits[role] = d['groups'], d['waits']
        assert len(groups[role]) == 12 and len(waits[role]) == 4
        for g in range(4):
            data = score.audit.load(score.run.path(role, g), set())
            for r in data['rows']:
                assert len(memory) == r['remembered']
                p = score.inspect(r, memory, role)
                if r['level'] is not None:
                    m, = [a for a in d['groups'] if a['seed'] == r['seed']]
                    assert m['posterior'] == p
            assert data['fits'] == memory
        assert len(memory) == 10
    saved = score.audit.load(score.ROOT/'results.json', set())
    assert not saved['passed'] and saved['checks']['motion']
    for key, value in score.grade(groups, waits).items():
        assert value == saved[key]
