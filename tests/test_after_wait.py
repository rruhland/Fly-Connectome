from scripts.continual import after_wait_score as study


def test_matched_waits_and_conditions():
    d = study.load(study.ROOT/'results.json',set())
    traces = {(r['role'],r['seed']):r for g in range(4) for r in study.sim.play.read(study.run.path(g))}
    assert len(traces)==117
    assert all(d[k]==v for k,v in study.grade(d['groups'],d['waits'],traces).items())
    for k in study.ROLES:
        a,b = d['groups'][k],d['waits'][k]
        assert len(a)==26 and len(b)==13 and len({r['parent'] for r in b})==13
        assert [r['scenario'] for r in a]==[0,1]*13
        assert [r['parent'] for r in a]==[r['parent'] for r in b for _ in range(2)]
        assert not d['scores'][k]['held']


def test_selection_uses_prior_availability_only():
    inputs = dict(measured=[dict(seed=i) for i in range(3)],
                  skip=[dict(seed=i,cue=dict(method=k)) for i,k in enumerate(('fixed','relative','flight'))])
    assert study.choose(inputs)['novel']==inputs['measured'][:2]+inputs['skip'][2:]
