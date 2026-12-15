from scripts.continual import table_drop as j,table_drop_score as s


def test_filtering_preserves_zero_when_no_reading():
    assert j.memory([(None,True),(.08,False),(.10,False)])['wins']==0.
    r = j.memory([(None,False),(-.08,True),(-.16,False)])
    assert r['carry']==r['frozen']==r['direction']==-.12
    assert r['wins']==-.08 and r['faults']==-.16


def test_recomputed_drop_counts():
    d = s.report()
    assert d==s._read(j.ROOT/'results.json')
    assert d['stats']['carry']['active']==4 and d['transfer']
    assert d['stats']['zero']['tens']==0
    for row in d['rows']:
        for role in j.ROLES:
            assert row[role]['total']>=row[role]['flights']
