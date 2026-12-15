from scripts.continual import prep_time_score as s


def test_reject_and_no_approach():
    reject = dict(invalid=dict(kind='clearance'))
    empty = dict(approach=None,award=[False]*3,windup_error=.2,windup_ref_error=.1)
    data = [dict(launch=i,trials=[t]) for i,t in enumerate([reject,empty])]
    result = s.summary(data,0)
    assert result['valid']==1 and result['rejected']==dict(clearance=1)
    assert result['offset_mm'] is None and not result['won']


def test_head_start_records():
    d = s.report()
    assert d==s._read(s.ROOT/'results.json')
    for r in d['times']:
        assert r['valid']+sum(r['rejected'].values())==d['options']
        assert set(r['stable'])<=set(r['won'])<=set(r['hit'])
