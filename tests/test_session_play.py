from scripts.continual import session_play_score as study


def test_last_estimate_uses_only_observed_corrections():
    m = study.run.Calibration('last')
    assert m.read(None)['estimate']==0.
    m.update(None,{},dict(adjusted=2.),[0.,.5,.5,.5,0.])
    assert m.read(None)['estimate']==.5
    m.update(None,{},dict(adjusted=None),[0.,0.,0.,0.,0.])
    assert m.read(None)['estimate']==.5


def test_sessions_keep_the_previous_reference():
    poses = {tuple(study.run.warmup(g)[-1]) for g in range(4)}
    assert len(poses)==4 and all(any(p) for p in poses)
    for g in range(4):
        rows = iter(study.sim.play.read(study.run.path(g)))
        for k in study.ROLES:
            previous = study.run.warmup(g)[-1]
            for j in range(7):
                r = next(rows)
                assert (r['role'],r['offer'])==(k,j)
                assert bool(r['warm'])==(j==0)
                assert len(r['idle'])==10 and all(t['issued']==previous for t in r['idle'])
                previous = r['trace'][-1]['issued']


def test_regrade():
    d = study.load(study.ROOT/'results.json',set())
    assert all(d[k]==v for k,v in study.grade(d['groups'],d['waits'],d['holds']).items())
    assert d['scores']['later']['filter']['n']==20
