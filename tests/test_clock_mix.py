from scripts.continual import clock_mix as study


def test_preserve_memory_on_missing_read_and_downweight_minor_disagreement():
    assert study.combine(55,45,None)['mixture']==55
    assert 55<study.combine(55,45,12)['mixture']<56
    assert 75<study.combine(40,45,35)['mixture']<=80


def test_sensitivity_to_unobserved_wrist_delay():
    d = study.load(study.ROOT/'results.json',set())
    for k in ('original','slower'):
        parts = {key:study.summary(rows,k) for key,rows in d['data'].items()}
        assert d[k]==dict(parts,checks=study.grade(**parts))
    assert all(d['original']['checks']['mixture'].values())
    assert not d['slower']['checks']['mixture']['stable']
