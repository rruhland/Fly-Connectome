from scripts.continual import relative_grip_score as audit
from scripts.continual.flight_lessons_score import load


def test_stable_camera_changed_racket():
    lesson = {'adjusted':2.,'original':1.}
    empty = dict(adjusted=None,original=None)
    model = audit.run.Offset('broad')
    assert model.read(8.) is None
    model.update(8.,[0.,0.,0.],lesson)
    assert model.read(4.)==-2.
    model.update(4.,[-2.,0.,0.],empty)
    assert model.read(8.)==2.
    assert model.read(None)==2.


def test_independent_bias_and_motion():
    d = load(audit.ROOT/'results.json',set())
    for g in range(4):
        assert len(audit.history(g,audit.sim.play.read(audit.run.path(g))))==28
    out = audit.grade(d['groups'],d['waits'],d['holds'])
    assert all(d[k]==v for k,v in out.items())
