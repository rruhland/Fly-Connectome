import numpy as np

from scripts.continual import sample_games as games,sample_cuts_score as cuts
from scripts.continual import body_games_score as score


def test_full_games_recompute_criteria_from_actual_starts():
    d = games.worker._read(games.ROOT/'results.json')
    active = {k:games.worker._read(games.ROOT/k/f'live-{i}.json.gz')['games']
              for i,k in enumerate(games.ROLES)}
    assert all(len(g)==12 and all(a['complete'] for a in g) for g in active.values())
    assert score.grade(active,d['records'])['checks']==d['checks']
    assert d['fixed']['delta']==12 and not d['fixed']['passed']
    assert sum(x['opponent_misses'] for x in d['summaries'].values())==0


def test_reissue_cuts_and_account_for_displacement():
    d = games.worker._read(cuts.ROOT/'results.json')
    assert d['all']==cuts.summary(d['rows'])
    for flag,name in [(True,'opening'),(False,'later')]:
        assert d[name]==cuts.summary([r for r in d['rows'] if r['opening']==flag])
    c = d['all']['contrasts']
    assert c['bounce-bank']['passed'] and not c['bounce-bank']['losses']
    assert len(c['bounce-sample']['losses'])==1


def test_sample_likelihood_uses_only_revealed_encoder_history():
    limits = np.tile(np.array([[.08],[-1.],[1.]]),(1,5))
    r = games.sample.samples(set())[0]
    e = games.sample.evidence(limits,r['ref'],r['u'],r['q'][0])
    changed = np.array(r['q'][0])
    changed[:,[0,4]] += 1.
    np.testing.assert_array_equal(e,games.sample.evidence(limits,r['ref'],r['u'],changed))
