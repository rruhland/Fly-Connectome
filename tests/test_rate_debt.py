from scripts.continual import rate_debt as study


def test_all_usable_third_contacts_and_upper_bound():
    d = study.load(study.ROOT/'results.json',set())
    assert all(d[k]==v for k,v in study.grade(d['data']).items())
    assert len(d['data'])==69
    for r in d['data']:
        assert r['rows'] and all(s['cap']>=r['actual']-1e-7 for s in r['rows'])
        assert all(s['lead']>0 for s in r['rows'])
        assert r['rows'][-1]['confirmed']
