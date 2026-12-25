from scripts.continual import one_lesson_score as study
from scripts.continual.flight_lessons_score import load


def test_relay_ignores_second_real_outcome():
    for mode in study.ROLES:
        m = study.run.Memory(mode)
        m.update(m.read([],0.),{'adjusted':1.},[])
        cue = m.read([dict(wrist=.25,side=None)],0.)
        m.update(cue,{'adjusted':9.},[])
        new = m.read([dict(wrist=None,side=None),dict(wrist=2.,side=None)],0.)
        assert new['estimate']==dict(once=0.,relay=3.25,replace=11.)[mode]
        assert m.count==(2 if mode=='replace' else 1)


def test_one_lesson_regrade():
    d = load(study.ROOT/'results.json',set())
    assert all(d[k]==v for k,v in study.grade(d['groups'],d['waits']).items())
    assert all(sum(v.values())==44 for v in d['sources'].values())
