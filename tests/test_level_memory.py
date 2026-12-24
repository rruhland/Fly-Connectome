import numpy as np

from scripts.continual import level_memory_score as score


def test_prior_weights_and_level_evidence():
    unit = 360/4096
    memory = [np.zeros((3, 8)).tolist(), np.eye(3, 8, k=0).tolist()]
    prep = [dict(measured=[0, 0, 0, 0], issued=[0, 5*unit, 0, 0]) for _ in range(30)]
    a, _, p = score.prepared(prep, memory, 'pooled')
    np.testing.assert_allclose(p, [.5, .25, .25])
    b, _, recall = score.prepared(prep, memory, 'recall')
    np.testing.assert_array_equal(a, b)
    assert recall[2] < .00001 and recall[1] > .9
    _, _, local = score.prepared(prep, memory, 'local')
    assert local.tolist() == [1.]


def test_replay_weights_and_retained_fits():
    root = score.run.ROOT
    groups = {}
    for role in score.run.ROLES:
        memory = []
        data = score.audit.load(root/f'{role}.json.gz', set())
        assert len(data['waits']) == 4 and not any(t['allowed'] or t['wrote'] for t in data['waits'])
        groups[role] = data['groups']
        by_seed = {m['seed']: m for m in data['groups']}
        for g in range(4):
            raw = score.audit.load(root/f'{role}-{g}.json.gz', set())
            for r in raw['rows']:
                assert len(memory) == r['remembered']
                p = score.inspect(r, memory, role)
                if r['level'] is not None:
                    assert by_seed[r['seed']]['posterior'] == p
            assert memory == raw['fits']
    summary = score.audit.load(root/'results.json', set())
    assert summary['early'] == score.compare_commands(set(), groups)
    assert [r['changed'] for r in summary['early']] == [9, 7, 8, 9]
    assert sum(r['conditional'] > r['prior'] for r in summary['early']) == 3
    assert not summary['passed']
