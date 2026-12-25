from scripts.continual import recalled_lesson_score as study


def test_direct_effect_and_exclusive_sources():
    d = study.load(study.ROOT/'results.json',set())
    assert all(d[k]==v for k,v in study.grade(d['groups'],d['holds']).items())
    assert d['failure']['scores']['nearest']['n']==10
    assert d['success']['scores']['nearest']['n']==22
    assert not set(d['failure']['credit'])&set(d['success']['credit'])
    for r in d['groups']['removed']:
        assert r['source']<r['seed']
