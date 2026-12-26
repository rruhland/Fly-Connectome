import numpy as np

from scripts.continual import motion_witness as model, motion_witness_score as score
from scripts.continual import signed_response_archive as archive


def test_velocity_split_and_missing_data():
    sample = model.Witness()
    assert sample.predict(None) is None
    x = model.features([.1, .2, 1.4, 0., -4.5, 0.], [.1, -.1, 1.36], [0., 1., .4])
    np.testing.assert_array_equal(sample.predict(x), np.zeros(3))
    sample.observe(x, [0., 1., .4], None)
    assert sample.n == 0
    e = np.array([.03, .03, .01])
    assert model.decide(np.array([1., 1., 0.]), e, 0.) == (1, 3)
    assert model.decide(np.array([0., 0., 1.]), e, 0.) == (2, 0)
    assert model.decide(None, e, 0.) == (0, 0)
    assert model.decide(np.zeros(3), e, 1.) == (0, 0)


def test_opportunities_and_decisions():
    data = archive.read(model.ROOT/'trials.json.gz')
    result = archive.read(model.ROOT/'results.json')
    for d in (data, result):
        assert all(archive.digest(k) == v for k, v in d['pins'].items())
    fit = data['prior']
    ids = set(fit['ids'] + fit['donors'])
    assert fit['n'] == 281
    for panel, group in data['groups'].items():
        new = {r['id'] for r in group}
        assert len(new) == 24 and ids.isdisjoint(new)
        ids.update(new)
        rows = score.reconstruct(group, fit)
        assert result['details'][panel] == rows
        assert result['stats'][panel] == score.summarize(rows)
        for r in rows:
            assert len({tuple(r['detail'][name]['award']) for name in model.ROLES[:4]}) == 1
    assert sum(g['independent'] for g in result['stats'].values()) == 16


def test_first_difference_vs_next_award():
    proof = archive.read(model.ROOT/'followup.json')
    assert all(archive.digest(k) == v for k, v in proof['pins'].items())
    rows = [r for group in proof['records'].values() for r in group]
    next_shots = [r for r in rows if 'next_paid' in r]
    assert len(rows) == 19 and len(next_shots) == 16
    assert all(len(set(r['paid'])) == 1 for r in rows)
    assert all(min(r['length']) > 4 for r in next_shots)
    assert {r['id'] for r in next_shots if len(set(r['next_paid'])) == 2} == {7270, 5697, 4905, 10309}


def test_four_selected_native_exchanges():
    proofs = [archive.read(model.ROOT/name) for name in ('cuts-0.json', 'exchange.json')]
    for proof in proofs:
        assert all(archive.digest(k) == v for k, v in proof['pins'].items())
    rows = proofs[-1]['rows']
    assert {int(k) for k in rows} == {7270, 5697, 4905, 10309}
    for row in rows.values():
        by_state = {(r['body'], r['ball']): r['legal'] for r in row['results']}
        assert len(by_state) == 4
        assert by_state[0, 0][0] != by_state[1, 1][1]
