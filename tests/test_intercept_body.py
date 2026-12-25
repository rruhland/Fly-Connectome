from scripts.continual import intercept_body_score as score,response_persistence as run
from scripts.continual import response_persistence_score as checks
import numpy as np


def test_acquired_stroke_is_independent_of_previous_arm_experience():
    d = score.worker._read(score.ROOT/'results.json')
    games = {k:score.worker._read(score.ROOT/k/f'live-{i}.json.gz')['games']
             for i,k in enumerate(score.ROLES)}
    assert all(len(g)==12 for g in games.values())
    assert score.contrasts(d['summaries'],games,d['records'])==d['contrasts']
    assert d['contrasts']['fixed_rolling']['passed']
    assert not d['contrasts']['carry_fixed']['passed']
    for k,s in d['summaries'].items():
        assert s['writes']==games[k][-1]['history']
        assert s['play']['misses']+s['play']['replies']==s['total']


def test_persistence_uses_only_completed_experience_and_preserves_reset_option():
    limits = np.tile(np.array([[.08],[-1.],[1.]]),(1,5))
    a,b = (run.Persistence(limits,flag) for flag in (True,False))
    for reader in (a,b):
        reader.begin()
        assert len(reader.priors)==1
        reader.likelihood[:] = 0.
        reader.likelihood[2] = 1.
        reader.begin()
        assert len(reader.priors)==2
        np.testing.assert_array_equal(reader.count,np.ones(2))
        reader.likelihood[:]=0.
        reader.likelihood[2] = 1.
        reader.begin()
        assert len(reader.history)==1 and (reader.priors>0.).all()
    assert a.count[1]>a.count[0] and np.isclose(a.count.sum(),3.)
    np.testing.assert_array_equal(b.count,np.ones(2))
    a.likelihood[:] = 0.
    a.likelihood[-2] = 1.
    before = a.count[1]/a.count.sum()
    a.begin()
    assert a.count[1]/a.count.sum()<before


def test_response_histories_and_scores():
    d = score.worker._read(run.ROOT/'results.json')
    for role,s in d['summaries'].items():
        phases = checks.partition(s,d['records'][role])
        assert phases==s['phases']
        assert sum(phases[k]['total'] for k in ('first','repeat','switch'))==s['total']
        assert phases['restore']['scores']==s['scores'][6:9]
        assert len(s['matched'])==12
        if role=='nominal':
            continue
        for row,r in zip(s['matched'],d['records'][role],strict=True):
            assert np.isclose(row['mae'][role],r['initial'])
            assert 0.<row['prior']<1.
    assert d['summaries']['current']['scores'][0]==d['summaries']['recent']['scores'][0]
    for k in ('recent','current'):
        c = d['contrasts']['learned_'+k]
        assert c['passed']==(c['score_pass'] and c['better_repeat'])
