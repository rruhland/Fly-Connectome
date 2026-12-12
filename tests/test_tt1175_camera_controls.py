from scripts.experimental import tt1176_camera_review as audit


def test_bounded_hardware_contrasts():
    record = audit.read(audit.ROOT/'summary.json')
    assert record == audit.review()
    roles = record['results']
    assert roles['neck57']['scores'] == [4]*8
    for name in ('neck57', 'common134', 'fixed'):
        r = roles[name]
        assert len(r['scores']) == 8
        assert r['hardware']['gap_m'] > .0025
        assert r['hardware']['blade'] == [0.,0.,-.098]
    assert roles['fixed']['hardware'] == roles['common134']['hardware']
    assert roles['neck57']['hardware']['fovy'] == 57
    assert roles['common134']['hardware']['fovy'] == 134
    assert roles['common134']['hardware']['module_g'] > roles['neck57']['hardware']['module_g']
    assert roles['old57']['hardware']['gap_m'] < -.003
    assert roles['old57']['hardware']['blade'] == [0.,0.,-.092]
    for p in record['matched'].values():
        assert all(len(scores) == p['n'] for scores in p['scores'].values())
        assert len({counts['ticks'] for counts in p['optical'].values()}) == 1
        assert all(0 < counts['estimates'] <= counts['ticks'] for counts in p['optical'].values())
