from scripts.continual import repeat_lesson_score as study


def test_all_fresh_retrievals_and_delays():
    d = study.load(study.ROOT/'results.json',set())
    assert all(d[k]==v for k,v in study.old.grade(d['groups'],d['holds']).items())
    assert d['delay']==study.delay(d['groups'])
    assert len(d['groups']['removed'])==38
    assert sum(r['failed'] for r in d['groups']['removed'])==12
    assert len(set(d['failure']['credit']) & set(d['success']['credit']))==0
    assert all(r['source']<r['seed'] for r in d['groups']['removed'])
