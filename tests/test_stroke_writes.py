from scripts.continual import stroke_writes as s


def test_interventions():
    a = s.report()
    b = s._read(s.ROOT/'results.json')
    for d in (a,b):
        d.pop('cpu')
    assert a==b
    for v in a['scores'].values():
        for r in sum(v['records'],[]):
            assert all(w['launch']!=r['launch'] for w in r['earlier'])
