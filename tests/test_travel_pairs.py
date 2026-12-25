import json
from scripts.continual import travel_pairs as study


def test_conditional_comparison():
    a = dict(travel=45,speed=165,rise=50,time=900,radius=5,wins=[1])
    b = dict(a,travel=20,wins=[])
    c = dict(b,speed=186)
    d = study.compare([a,b,c])
    assert d['yes']==1 and d['no']==2 and d['n']==1
    assert d['delta']==25 and d['larger']==1
    assert d['best']['travel'] and not d['best']['speed']
    assert study.compare([a]) is None


def test_all_active_prefixes_accounted_for():
    d = json.loads((study.ROOT/'results.json').read_text())
    v = json.loads(study.OLD.read_text())
    grouped = {r['seed']:r['prefixes'] for r in d['rows']}
    assert len(grouped)==26
    for r in v['rows']:
        if 'choices' in r:
            p = grouped[r['seed']]
            assert sorted(j for a in p for j in a['wins']+a['losses'])==r['choices'][0]
            assert sorted(j for a in p for j in a['wins'])==r['choices'][1]
            assert study.compare(p)==d['summary'].get(str(r['seed']))
