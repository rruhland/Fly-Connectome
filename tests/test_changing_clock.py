from scripts.continual import changing_clock_score as study


def test_rebuild_changing_clock_scores():
    d = study.load(study.ROOT/'results.json',set())
    result = study.grade(d['groups'],d['waits'],d['holds'],d['ages'])
    assert all(d[k]==v for k,v in result.items())
    for k in study.ROLES:
        assert d['sections']['changed'][k]['n']==12 and d['sections']['same'][k]['n']==32
        for g in range(4):
            rows = d['ages'][k][13*g:13*(g+1)]
            assert len(set(r['actual'] for r in rows))==3
            assert len(set(r['wrist'] for r in rows))==1
            assert rows[0]['age']==rows[1]['age']
            if k=='startup':
                assert len(set(r['age'] for r in rows))==1


def test_stationary_first_offer_preserves_anchor():
    arm = study.run.Timing('adapt')
    arm.age = arm.start_age = 55
    arm.finish([dict(encoder=[0.]*3,obs=dict(now=0,frames=[]))],True)
    assert arm.age==55 and arm.taps is None and arm.anchor.entries==[]
