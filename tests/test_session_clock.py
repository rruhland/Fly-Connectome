from scripts.continual import session_clock_score as study


def test_labels_and_mechanical_effects_are_distinct():
    d = study.load(study.ROOT/'results.json',set())
    labels = study.load(study.labels.ROOT/'results.json',set())['data'][study.source.ROOT.name]
    result = study.grade(d['groups'],d['waits'],d['clocks'],labels,d['motion'])
    assert all(v==d[k] for k,v in result.items())
    assert d['quality']['n']==37
    assert all(len(v)==4 for v in d['waits'].values())
