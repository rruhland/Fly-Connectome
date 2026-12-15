from scripts.continual import grip_credit as s


def test_earlier_writes_and_changed_decisions():
    d = s._read(s.ROOT/'results.json')
    assert all(s.digest(k)==v for k,v in d['pins'].items())
    for i,name in enumerate(('cl088','cl101')):
        a = s.study(*s.load(i,set()))
        assert d['studies'][name]==a
        for role,v in a['interventions'].items():
            assert all(r['from_index']<r['to_index'] for r in v['queries'])
            assert all(not r['won'] for r in v['queries'] if role=='faults')
            assert all(r['new_grip'] or r['new_camera'] for r in v['queries'])
        for subset,v in a['interventions']['cold']['summary'].items():
            assert v['reversed']['net']>=2
        assert len(a['orders'])==24


def test_abstention_and_best_complete_trajectory():
    d = s._read(s.ROOT/'results.json')['studies']['cl101']
    rows = d['versus_cold']['faults']
    assert sum(r['delta'] for r in rows if r['a']=='reset')==4
    assert sum(r['delta'] for r in rows)==5
    assert all(x<=y for row in d['choices'].values()
               for x,y in zip(row['scores'],d['choices']['best']['scores'],strict=True))
