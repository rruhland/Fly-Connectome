import numpy as np
import pytest

from scripts.continual import stroke_attribution_score as causal, landing_freedom_score as region
from scripts.continual import movement_recall_score as recall, stroke_risk as risk, inward_evidence as inward


def load(path):
    return causal.load(path, set())


def rows(root):
    return [r for slot in range(4) for r in load(root/f'case-{slot}.json.gz')['rows']]


def test_attribution_includes_every_decision_and_rebuilds_alarms():
    src = rows(causal.ROOT)
    out = load(causal.ROOT/'results.json')
    assert len(src) == len({(r['id'], r['leg']) for r in src}) == 320
    assert all(r['wins'][0][0] == (r['leg'] < r['total']) for r in src)
    for i, k in enumerate(('909', '914')):
        assert causal.panel([r for r in src if r['game']//24 == i]) == out['panels'][k]
    assert not out['motion'] and not out['optics']


def test_landing_offset_minimizes_regularized_objective():
    e = np.array([[.1, -.3], [4., -6.]])
    z = np.zeros((2, 12))
    residual, cost = region.trial.region_error(e, z)
    delta = cost*region.trial.BOX/.35
    np.testing.assert_allclose(abs(delta[1]), region.trial.BOX)
    scale = .37*(-np.expm1(-.54*.69)/.54)
    np.testing.assert_allclose(residual, e-delta/scale)
    for sign in (-1, 1):
        alt = np.clip(delta+.001*sign, -region.trial.BOX, region.trial.BOX)
        assert np.all(residual**2+cost**2 <= (e-alt/scale)**2+(.35*alt/region.trial.BOX)**2+1.e-12)


def test_recall_scope_and_counterfactual_ceilings():
    x = rows(recall.ROOT)
    assert recall.compare(x) == load(recall.ROOT/'results.json')['combined']
    assert {(r['id'], r['leg']) for r in x} == {
        (r['id'], r['leg']) for r in rows(region.ROOT) if 'wins' in r}
    assert sum(not r['wins'][0][0] for r in x) == 38
    assert sum(r['leg'] == 0 for r in x) == 1


def test_cue_predictions_use_only_earlier_public_outcomes():
    d = load(risk.ROOT/'results.json')
    history = []
    for r in d['rows']:
        for role in risk.ROLES:
            h = history if role == 'cold' else d['previous'] if role == 'fixed' else d['previous']+history
            assert r['decision'][role] == risk.predict(h, np.array(r['cue']), r['radius'], role)
        history.append(r)
    assert risk.grade(history, 'decision') == d['stats']['all']['decision']
    assert sum(r['fault'] for r in history) == 24


def test_inward_stops_without_future_evidence():
    def stream(cue):
        for i in range(min(cue, 4)+1):
            yield [0, .45, 1.1, 0, -4, 1], i == cue
        raise AssertionError('read beyond stopping point')
    assert inward.read(stream(3)) == (3, None)
    assert inward.read(stream(4)) == (4, None)
    i, x = inward.read(stream(6))
    assert i == 4 and x.shape == (6,)
    with pytest.raises(ValueError):
        inward.read([])


def test_early_counts_exclude_fallbacks():
    d = load(inward.ROOT/'results.json')
    for lead, summary in d['summary'].items():
        selected = [r for r in d['rows'] if r['lead'] >= int(lead)]
        assert risk.grade(selected, 'early') == summary['now']
        assert len(selected) == summary['n']
    assert d['summary']['4']['now']['stats']['carry']['true'] == 6
    assert not d['passed']
