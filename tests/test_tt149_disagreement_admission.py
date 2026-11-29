import numpy as np

from scripts.experimental import tt149_disagreement_admission as study


def vote(legal, votes, score, separates=True):
    return dict(legal=legal, votes=votes, score=score, separation=separates)


def test_disputed_missing_candidate_is_the_only_extra_licensed_move():
    commands = [np.full((26,6), j/10) for j in range(4)]
    old = [vote(True, 2, -2), vote(False, 0, 1), vote(False, 0, 2), vote(True, 1, 0)]
    alternative = [vote(False, 0, 5), vote(False, 2, 3), vote(True, 1, .2), vote(True, 2, -.5)]
    assert study.admit(old,alternative,commands)[0] == {'ordinary':0,'legacy_ranked_reject':1,'horizontal_admission':2}
    alternative[0] = vote(True,2,.01)
    assert study.admit(old,alternative,commands) == ({},'supported original incumbent')
    alternative[0] = vote(False,0,5)
    alternative[2]['votes'] = 0
    assert study.admit(old,alternative,commands) == ({},'no corroborated nominal rejection')


def test_signed_rates_respect_original_slew_then_fade_to_hold():
    reference=np.zeros(6)
    stride=np.full(6,.1)
    paths=study.rate_path(np.ones((4,6)),reference,stride,-np.ones(6),np.ones(6))
    assert paths.shape==(26,6)
    assert np.max(paths)==.8
    np.testing.assert_allclose(paths[:12], .8)
    np.testing.assert_allclose(paths[12], .4)
    np.testing.assert_allclose(paths[13:],0.,atol=1e-13)


def test_disjoint_real_order_and_budget_receipts():
    plan=study.checked()
    items=plan['practice'] + plan['controls']
    assert not {r['id'] for r in items} & {r['id'] for r in plan['assessment']}
    assert not {r['id'] for r in items + plan['assessment']} & set(plan['source_exclusions'])
    data=study._read(study.OUT)
    assert data['complete'] and data['protocol']==study._hash(study.PLAN)
    assert [r['case'] for r in data['rows']]==items
    for r in data['rows']:
        if 'legacy' in r:
            assert len(r['legacy'])==len(r['horizontal'])==plan['budget']+1
    assert data['summary']==study.summarize(data['rows'])


def test_diagnostic_executes_the_two_withheld_choices_without_opening_transfer():
    plan=study._read(study.AMBIGUITY_PLAN)
    data=study._read(study.AMBIGUITY)
    assert data['complete'] and data['protocol']==study._hash(study.AMBIGUITY_PLAN)
    assert [r['case'] for r in plan['items']]==[r['case'] for r in data['rows']]
    assert not study._read(study.OUT)['summary']['advances']
    for row0 in data['rows']:
        assert set(row0['actual']) == {'ordinary','horizontal_admission'}
        for receipt in row0['actual'].values():
            assert receipt['matched_far_hit'] and receipt['matched_near_bounce']
            assert not receipt['clearance']['penetration_samples']
            assert (receipt['referee_since_fork']['1'] > 0)==receipt['landed']
