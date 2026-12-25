from scripts.continual import late_push as study


def test_last_push_is_compared_to_contact_per_command():
    d = study.load(study.ROOT/'results.json',set())
    for panel in d['results'].values():
        assert panel['summary']==study.grade(panel['data'])
        assert len(panel['data'])==48
        for row in panel['data']:
            for c in row['checks']:
                assert 0<c['h']<=1 and any(c['du'])
                if c['lead'] is None:
                    assert not c['late']
                elif c['at'] is not None:
                    assert c['late']==(round(c['lead'],7)<c['at'])
