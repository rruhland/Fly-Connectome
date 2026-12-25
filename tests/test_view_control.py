from scripts.continual import view_control_score as study


def test_control_masks_measurements():
    x = dict(wrist=[1.]*6)
    m = study.run.Visual('shadow')
    m.initial = .25
    m.update(x,dict(estimate=1.),dict(adjusted=None),[0.])
    assert m.read(x)['source'] is None
    m.update(x,dict(estimate=1.),dict(adjusted=-2.),[.7])
    assert m.read(x)==dict(estimate=1.,source=1,method='flight')


def test_identical_prefix_diagnosis():
    d = study.load(study.ROOT/'results.json',set())
    assert study.summary(sum(d['data'],[]))==d['diagnostic']
    assert [next((r['seed'] for r in v if r['changed']),None) for v in d['data']]==d['first']
    assert all(d[k]==v for k,v in study.base.contrast(d['groups'],d['waits'],d['holds'],('nearest','shadow')).items())
