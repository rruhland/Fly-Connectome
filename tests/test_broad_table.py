"""CL1769. Evidence windows, age assignment and historical intervention accounting."""
import json

import numpy as np
import pytest

from scripts.continual import broad_table as policy
from scripts.continual import broad_table_native as job
from scripts.continual import broad_table_challenge as challenge
from scripts.continual import broad_table_score as score
from scripts.continual import broad_table_check as check


@pytest.fixture(scope='module')
def primary():
    return score.read(job.TRIALS)


@pytest.fixture(scope='module')
def other():
    return score.read(challenge.OUT)


def test_reference_timing_and_history_boundaries():
    ages = np.array([3, 0, 2, 1, 0])
    increments = np.tile(np.arange(10., 15.), (8, 1))*policy.COUNT
    delivered = job.deliver(increments, ages)
    q = np.vstack((np.zeros(5), np.cumsum(delivered, axis=0)))
    for axis, d in enumerate(ages):
        np.testing.assert_allclose(q[:, axis], increments[0, axis]*np.maximum(0, np.arange(9)-d))
    blind = np.zeros((2, 5)), np.zeros((1, 5))
    carry = policy.Observer(None, 'raw')
    prefix = policy.Observer(np.eye(15, 5), 'prefix')
    reset = policy.Observer(np.eye(15, 5), 'reset')
    previous = policy.Observer(np.eye(15, 5), 'previous')
    assert not previous.choose(q, increments).any()
    np.testing.assert_array_equal(previous.choose(*blind), ages)
    for model in (carry, reset, prefix):
        np.testing.assert_array_equal(model.choose(q, increments), ages)
        model.begin()
    np.testing.assert_array_equal(carry.choose(*blind), ages)
    assert not reset.choose(*blind).any() and not prefix.choose(*blind).any()


def test_evidence_uses_only_completed_reads():
    q = np.arange(45.).reshape(9, 5)*policy.COUNT
    x = policy.features(q)
    np.testing.assert_array_equal(x[0, 10:], np.zeros(5))
    for k in range(1, 8):
        np.testing.assert_array_equal(policy.features(q[:k+1]), x[:k])
    with pytest.raises(ValueError):
        policy.features(q[:1])
    with pytest.raises(ValueError):
        policy.features(np.vstack((q, q[-1])))
    with pytest.raises(ValueError):
        policy.evidence(x[:, :5], q)
    with pytest.raises(ValueError):
        policy.fit([])


def test_age_specific_join_preserves_causal_revision():
    rng = np.random.default_rng(1769)
    keys = rng.normal(0, .04, size=(64, 6))
    code = rng.normal(0, .02, size=(64, 11))
    limits = np.array([[.08]*5, [-.35]*5, [.35]*5])
    f = np.array([0., 0., .41, 0., 0., 0.])
    args = (keys, code, None), f, np.zeros(5), np.zeros(5), np.zeros(5), limits
    ages = np.array([3, 0, 2, 1, 0])
    before = policy.ending(*args, ages, {'length': 6})
    for i, age in enumerate(ages):
        fixed = policy.join(*args, np.full(5, age))
        np.testing.assert_array_equal(before[:, i], fixed[:, i])
    after = policy.ending(*args, ages, dict(length=2, changed=True, gain=.7, weight=.5,
                                             delta=[.02, 0., .02, 0., .1, .3]))
    np.testing.assert_array_equal(before[:4], after[:4])
    assert np.max(abs(after)) <= .8 and np.any(before[4:] != after[4:])


def test_native_assignments_are_not_learning_inputs():
    for panel in (914, 1102):
        phases = [job.schedule(panel, g)[0] for g in range(24)]
        assert phases == ['first']*6+['changed']*12+['restored']*6
        second = [challenge.schedule('alternating', panel, g)[1] for g in range(24)]
        assert all(a.sum() == 6 for a in second)
        np.testing.assert_array_equal(second[0], second[12])
        assert not np.array_equal(second[0], second[6])


def test_pinned_inputs(primary, other):
    hashes = {}
    for bundle in (primary, other, json.loads(score.REPORT.read_bytes()), json.loads(check.REPORT.read_bytes())):
        for path, value in bundle['pins'].items():
            assert hashes.setdefault(path, value) == value
    assert all(job.digest(p) == h for p, h in hashes.items())
    assert all(job.digest(p) == h for p, h in {**job.LOCKS, **challenge.LOCKS}.items())


def test_practice_only_inverse(primary, other):
    games = score.read(job.PRACTICE)['games']
    samples = list(job.practice(games))
    model, count = policy.fit(samples)
    np.testing.assert_array_equal(primary['weights'], model)
    assert primary['samples'] == count == len(samples)*8
    diagonal = challenge.diagonal(samples)[0]
    np.testing.assert_array_equal(diagonal, other['mono'])
    assert np.count_nonzero(diagonal) == 15
    known = {g['points'][0]['card']['id'] for g in games}
    held = {r['id'] for r in primary['rows']}
    assert (len(known), len(held)) == (24, 48)
    assert known.isdisjoint(held)


def test_choices_from_exact_public_prefix(primary, other):
    weights = np.array(primary['weights'])
    readers = [policy.Observer(weights, role) for role in policy.ROLES]
    for r in primary['rows']:
        if r['leg'] == 1:
            for reader in readers:
                reader.begin()
        q, du = score.observation(primary, r)
        actions = [m.choose(q, du).tolist() for m in readers]+[r['delay']]
        assert actions == [r['outcomes'][k]['ages'] for k in r['ids']]
        np.testing.assert_array_equal(readers[0].prob, r['belief'])
    for group in ('original', 'alternating'):
        models = challenge.observers(weights, np.array(other['mono']))
        subset = [r for r in other['rows'] if r['group'] == group]
        for r, old in zip(subset, primary['rows'], strict=True):
            assert (r['id'], r['leg']) == (old['id'], old['leg'])
            sample = r['outcomes'][0]
            issued = np.array(sample['u'][:r['lead']])
            selected = challenge.assigned(models, r['leg'], sample, r['lead'], issued,
                                          np.array(primary['limits']))
            assert selected+[r['delay']] == [r['outcomes'][k]['ages'] for k in r['ids']]
            for tape in r['outcomes']:
                assert tape['q'][:r['lead']+1] == sample['q'][:r['lead']+1]
                np.testing.assert_array_equal(issued, tape['u'][:r['lead']])
                if tape['legal']:
                    assert tape['hit'] and all(isinstance(x, bool) for x in tape['shifts'])
                else:
                    assert tape['shifts'] == [None, None]


def test_archive_scores_and_gates(primary, other):
    report = json.loads(score.REPORT.read_bytes())
    details = json.loads(check.REPORT.read_bytes())
    assert len(primary['rows']) == 228 and len(other['rows']) == 456
    assert report['result'] == dict(complete=True, protected=True, memory=False,
                                    broad=False, advance=False)
    assert report['result'] == score.verdict(report['groups'])
    assert report['groups']['changed']['roles']['carry']['all_exact'] == 0
    assert report['groups']['changed']['roles']['raw']['all_exact'] == 108
    for group in ('original', 'alternating'):
        expected = details[group]['all']['roles']
        subset = [r for r in other['rows'] if r['group'] == group]
        for i, key in enumerate(challenge.ROLES):
            grades = [r['outcomes'][r['ids'][i]] for r in subset]
            assert expected[key]['legal'] == sum(a['legal'] for a in grades)
            assert expected[key]['stable'] == sum(a['legal'] and all(a['shifts']) for a in grades)
    assert not details['original']['memory']
    assert details['original']['all']['roles']['raw']['legal'] == 182


def test_retention_and_figure(other):
    from scripts.continual import broad_table_audit as audit, broad_table_plot as visual

    records = json.loads((audit.ROOT/'retention.json').read_bytes())
    assert all(job.digest(p) == h for p, h in records['pins'].items())
    stock = score.read(audit.STOCK)['rows']
    raw = other['roles'].index('raw')
    for group in ('original', 'alternating'):
        rows = [r for r in other['rows'] if r['group'] == group]
        report = audit.compare(rows, stock, raw, raw)
        assert records[group]['raw'] == report
        assert not report['gained'] and not report['stable_losses'] and not report['stable_gains']
        assert report['lost'] == ([[13998, 2]] if group == 'original' else [])
    assert visual.figure(json.loads(audit.REPORT.read_bytes())) == (audit.ROOT/'joints.svg').read_text()
