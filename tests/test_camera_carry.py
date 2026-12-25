from scripts.continual import camera_carry_score as study


def test_single_change_schedule_and_replay():
    d = study.load(study.ROOT/'results.json',set())
    assert all(d[k]==v for k,v in study.grade(d['groups'],d['waits'],d['holds']).items())
    for k,rows in d['groups'].items():
        assert [d['events'][k][e]['n'] for e in ('grip','wrist','repeat','back')]==[8,8,20,8]
        for r in rows:
            j = r['offer']
            assert r['event']==study.event(study.SCHEDULE[r['group']],j)
            source = r['cue']['source']
            if source is not None:
                assert source<j and rows[r['group']*10+source]['feedback']
                assert k in ('nearest','recent')
    for g in range(4):
        a = study.SCHEDULE[g]
        assert study.event(a,2)==('wrist' if g%2 else 'grip')


def test_anchor_and_flight_are_independent():
    x = dict(wrist=[1.]*6)
    for k in study.ROLES:
        m = study.run.Memory(k)
        m.initial = 1.
        m.anchor.entries.append((x['wrist'],1.))
        m.update(x,{},dict(adjusted=2.),[.5])
        assert m.read(x)['estimate']==(1.5 if k in ('nearest','recent') else 1.)
        assert m.read(dict(wrist=None))['estimate']==1.
        m.update(x,{},dict(adjusted=None),[.5])
        assert m.read(x)['source']==(0 if k in ('nearest','recent') else None)
