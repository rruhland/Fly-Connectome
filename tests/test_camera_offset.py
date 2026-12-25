from scripts.continual import camera_offset_score as study


def test_encoder_adjustment_and_visible_updates():
    first = dict(wrist=[1.]*6,slopes=[4.]*5,idle=[[0.,1.,1.,1.,0.]]*5,views=None)
    second = dict(first,slopes=[-1.]*5,idle=[[0.,0.,0.,0.,0.]]*5)
    for k in study.ROLES:
        m = study.run.Bias(k)
        m.backup.initial = 2.
        a = m.read(first)
        assert a['raw']==1. and a['estimate']==2.
        m.update(first,a,dict(adjusted=None),[1.])
        assert m.read(second)['estimate']==0.
        m.update(first,a,dict(adjusted=2.),[1.])
        assert m.read(second)['estimate']==(-.5 if k=='update' else 0.)
        assert m.read(dict(second,slopes=[]))['estimate']==2.


def test_calibration_regrade():
    d = study.load(study.ROOT/'results.json',set())
    assert all(d[k]==v for k,v in study.grade(d['groups'],d['waits'],d['holds'],d['budget']).items())
    for k in ('update','locked'):
        assert d['budget'][k]['seconds']==d['budget']['nearest']['seconds']
