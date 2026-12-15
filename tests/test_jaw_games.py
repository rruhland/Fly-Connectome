from scripts.continual import jaw_games_score as previous, fresh_jaws_score as fresh


def test_catalogs_and_scores():
    for job in (previous,fresh):
        saved = job._read(job.ROOT/'results.json')
        assert all(job.digest(k)==v for k,v in saved['pins'].items())
        for panel in saved['panels']:
            for v in panel['scores'].values():
                assert v['openings']+v['zeros']==16
                assert sum(i['total'] for i in v['history'])==v['total']
                assert sum(i['total']-i['misses'] for i in v['history'])==v['replies']
            assert not panel['continued']
    fresh.job.verify()
    assert not saved['passed']
