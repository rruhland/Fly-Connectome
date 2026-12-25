from scripts.continual import flex_effect as study


def test_fixed_command_accounting():
    d = study.load(study.ROOT/'results.json',set())
    for k,v in d['data'].items():
        assert len(v)==48 and d['parts'][k]==study.grade(v)
        for p in d['parts'][k].values():
            for row in [p['all'],p['active'],*p['by_source'],*p['by_origin']]:
                assert row['rigid']-row['flex']==len(row['losses'])-len(row['gains'])
            assert sum(row['n'] for row in p['by_origin'])==p['active']['n']
            assert sum(row['n'] for row in p['by_source'])==p['active']['n']
