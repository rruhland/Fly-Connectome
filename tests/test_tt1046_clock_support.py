import numpy as np

from scripts.experimental import tt1046_clock_support as audit
from scripts.experimental.tt4_transfer_trial import _read


def test_mixed_observations_cannot_change_reference_or_threshold():
    rng = np.random.default_rng(1046)
    keys = {name: rng.normal(size=(60, 12)) for name in ('base', 'standard', 'tt994')}
    cutoff, flags = audit.distances(keys, audit.SUBSETS['both_times'])
    keys['tt994'][:, 0] += 100.
    new, altered = audit.distances(keys, audit.SUBSETS['both_times'])
    assert new == cutoff
    np.testing.assert_array_equal(flags['standard'], altered['standard'])
    assert altered['tt994'].all() and not flags['tt994'].all()


def test_clock_position_table_accounts_for_every_approach():
    report = _read(audit.ROOT/'summary.json')['report']
    assert report['both']['groups']['all'] == dict(attempts=98, faults=40)
    assert report['tt994']['joint']['01'] == dict(attempts=58, faults=12)
    for group in report.values():
        assert sum(row['attempts'] for row in group['joint'].values()) == group['n']
        assert sum(row['faults'] for row in group['joint'].values()) == group['faults']
    assert {v['attempts'] for v in report['standard']['groups'].values()} == {73}
