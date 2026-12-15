from scripts.continual.unseen_choices_score import report


def test_independent_panels():
    r = report()
    assert not r['usable'] and not r['writes']
    for p,n,base in zip(r['panels'],[23,29],[9,16]):
        assert p['opportunity']['n']==n and p['opportunity']['legal']['stock']==base
        a = p['roles']['online']
        assert sum(r['n'] for r in a['effects'].values())==n-1
        assert a['nominal']['gain']==len(p['saved'])
        assert a['nominal']['loss']==len(p['lost'])
