from scripts.continual import drop_drift as drift
from scripts.continual.flight_lessons_score import load


def test_later_frames_do_not_change_earlier_lesson():
    recordings, digest = drift.real()
    result = load(drift.ROOT/'results.json',set())
    assert result['desk']=={drift.eye.DESK:digest}
    assert drift.sequence(recordings.items())==result['groups']['desk']
    for marks in recordings.values():
        seen,ready = drift.observe(marks)
        assert drift.observe([m for m in marks if m.read<seen])==(None,None)
        assert drift.observe([m for m in marks if m.read<ready])==(seen,None)
    for k,seq in result['groups'].items():
        assert drift.grade(seq)==result['scores'][k]


def test_missing_drop_no_zero_update():
    m = drift.Direction()
    m.update(dict(drift_r=2.,interval_ms=200.))
    m.update(None)
    assert m.prediction()['average']==10.
    m.update(dict(drift_r=-2.,interval_ms=100.))
    assert m.prediction()==dict(first=10.,last=-20.,zero=0.,average=-5.,displacement=0.)
