from scripts.continual import retrieve_view_score as study


def test_measured_only_and_order():
    x = [0.]*6
    for k,want in [('nearest',0),('recent',2),('farthest',1)]:
        m = study.run.Memory(k)
        assert m.read(x)['source'] is None
        for offset in (0.,.02,.01):
            m.update([0.,offset,0.,0.,0.,0.],{},dict(adjusted=2.),[1.])
        m.update(x,dict(estimate=99.),dict(adjusted=None),[0.])
        assert m.read(x)['source']==want
        assert m.read(None)==dict(estimate=0.,source=None)


def test_regrade():
    d = study.load(study.ROOT/'results.json',set())
    assert all(d[k]==v for k,v in study.grade(d['groups'],d['waits'],d['holds']).items())
    for k in d['motion']:
        assert d['motion'][k]['nearest']['seconds']==d['motion'][k]['other']['seconds']
        assert d['parts']['back']['scores'][k]['n']==8
