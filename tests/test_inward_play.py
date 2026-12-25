from scripts.continual import inward_play_score as score


def test_practice_refit_and_frozen_estimate():
    games = score.fit.read(909,'carry',set())
    estimate = score.run.practice(games)
    assert estimate.n==159
    for role in ('fixed','cold','inward'):
        recorded = score.fit.read(1102,role,set())
        audit = score.audit(role,recorded[:2],games)
        counts = [r['n'] for r in audit['rows']]
        assert counts[0]==(0 if role=='cold' else estimate.n)
        assert (len(set(counts))==1)==(role=='fixed')


def test_complete_games_have_replayed_scores():
    result = score._read(score.ROOT/'results.json')
    for k,s in result['stats'].items():
        assert len(s['scores'])==24 and sum(s['scores'])==s['total']
        assert s['motion']['misses']+s['motion']['replies']==s['total']
        if k!='inward':
            d = result['diffs'][k]
            assert d['net']==result['stats']['inward']['total']-s['total']
