from scripts.continual import first_roll_score as score


def test_pinned_release_records():
    d = score.report()
    assert d==score._read(score.ROOT/'results.json')
    assert d['transfer'] and d['unchanged'] and not d['adaptation']
    assert d['stats']['carry']['tens']==8
    assert d['stats']['none']['flights']==[1]*8
    assert d['stats']['reverse']['flights']==[1]*8
    for row in d['rows']:
        assert row['act']==row['twist']
        assert row['carry']['actions']!=row['frozen']['actions']
        if row['twist']:
            assert row['carry']['actions']!=row['none']['actions']
        else:
            assert row['carry']==row['none']==row['reverse']


def test_requires_benefit_on_both_signs():
    rows = score._read(score.ROOT/'results.json')['rows']
    for row in rows:
        if row['twist']==2:
            row['none'] = row['carry']
    assert not score.metrics(rows)['transfer']
