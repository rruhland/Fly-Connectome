"""CL1727 regression and causality tests, independent of native setup."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import pytest

from scripts.continual import strike_choice as policy, strike_choice_score as score
from scripts.continual import strike_choice_diagnosis as diag


def test_monotone_prior_and_ties():
    assert policy.estimate([], 1.) == .85
    # The two middle tied samples pool with an adjacent higher observation.
    history = [(3., True), (0., True), (1., True), (1., False), (5., False)]
    assert policy.estimate(history, 0.) == pytest.approx(2/3)
    assert policy.estimate(history, 1.) == pytest.approx(3/5)
    assert policy.estimate(history, 2.) == pytest.approx(3/5)
    assert policy.estimate(history, 4.) == pytest.approx((3/5 + 1/3)/2)
    assert policy.estimate(history, 10.) == pytest.approx(1/3)
    # Shrinkage would invert the first two blocks without pooling again.
    unequal = [(0., True)] + [(1., True)]*8 + [(1., False)]
    assert policy.estimate(unequal, 0.) == pytest.approx(11/14)
    assert policy.estimate(unequal, 2.) == pytest.approx(11/14)


def test_eligible_and_chosen_only():
    prior = [(.10, False)]
    learner = policy.Choice(prior)
    assert not learner.decide(.055)[0]
    assert learner.decide(.10)[0]
    learner.observe(.10, True, False)
    # A tie now protects the ordinary movement. No ordinary outcome was observed.
    assert learner.decide(.10) == (False, 1/3, 1/3)
    assert learner.ordinary == prior
    learner.observe(.10, False, False)
    assert learner.decide(.10) == (True, 1/4, 1/3)
    assert len(prior) == 1
    for x in (float('nan'), -1., float('inf')):
        with pytest.raises(ValueError):
            learner.decide(x)


def test_replay_cannot_use_other_awards():
    prior = [(.10, False)]
    rows = [dict(gap=.1, leg=i+1, legal=[False, False]) for i in range(5)]
    first = score.replay(rows, prior, 'carry')
    assert [d[0] for d in first] == [True, False, True, False, True]
    for row, (chosen, _, _) in zip(rows, first, strict=True):
        row['legal'][not chosen] = True
    assert score.replay(rows, prior, 'carry') == first
    rows[1]['leg'] = 1
    assert score.replay(rows, prior, 'reset')[1][0]
    assert not score.replay(rows, prior, 'carry')[1][0]
    assert all(d[0] for d in score.replay(rows, prior, 'frozen'))


def test_threshold_and_diagnostic_ranks():
    rows = [dict(gap=.10, legal=[False, True]),
            dict(gap=.08, legal=[True, False]),
            dict(gap=.07, legal=[False, True])]
    assert score.threshold(rows, 'legal') == dict(total=2, gap=.08, refits=1, arbitrary=3)
    assert diag.rank([(1, False)]) is None
    assert diag.rank([(1, True), (1, False), (2, False)]) == .75


def test_archived_receipts():
    with gzip.open(diag.SOURCE) as f:
        primary = json.load(f)
    secondary = json.loads((score.ROOT/'diagnosis.json').read_bytes())
    for data in (primary, secondary):
        for path, digest in data['pins'].items():
            assert sha256(Path(path).read_bytes()).hexdigest() == digest
    prior = [(r['radius'], not r['fault']) for r in json.loads(score.PRIOR.read_bytes())['previous']]
    for prep in ('continual', 'fixed'):
        evidence = primary[prep]
        assert not evidence['advance']
        for mode in ('carry', 'frozen', 'kernel'):
            assert evidence['decisions'][mode] == [list(d) for d in score.replay(evidence['rows'], prior, mode)]
        summary = secondary[prep]['all']
        assert summary['selected']['carry'] == {'both_failed': 9}
    panels = primary['continual']['panels']
    assert panels['all']['roles']['frozen']['legal'] == dict(total=184, gained=3, lost=1, miss_rescues=1)
    assert panels['914']['bounds']['stable']['total'] == 86


def test_paired_opportunity_audit():
    with gzip.open(diag.SOURCE) as f:
        result = json.load(f)
    raw = json.loads((score.ROOT/'diagnosis.json').read_bytes())
    for name in ('continual', 'fixed'):
        rows = raw[name]['rows']
        assert len(rows) == 71
        hardest = sorted(rows, key=lambda row: row['gap'])[-11:]
        assert sum(row['carry'] for row in hardest) == 9
        assert all(r['previous_trials'] == r['previous_both_failed'] for r in rows)
        for panel, expected in raw[name]['panels'].items():
            assert diag.describe([r for r in rows if r['panel'] == int(panel)]) == expected
        launches = [set(r['id'] for r in result[name]['rows'] if r['panel'] == k)
                    for k in (914, 1102)]
        assert len(launches[0]) == len(launches[1]) == 24
        assert not launches[0] & launches[1]
        assert all(item['frozen']['replay'] < 0 for item in result[name]['deletion'])
