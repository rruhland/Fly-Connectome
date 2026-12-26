import pytest
from scripts.continual import partial_flight as model
from scripts.continual.desk_landmarks import Mark


def test_quadratic_peak_needs_no_future_mark():
    marks = [Mark(-30,0,10,0),Mark(0,30,6,0),Mark(35,65,2,0)]
    for t in (65,100,131,164):
        marks.append(Mark(t,t+30,5.-3.*((t-122)/87)**2,0))
    def available():
        yield from marks
        pytest.fail('Looked beyond the first peak')
    row = model.estimate(available())
    assert row['peak']==pytest.approx(122)
    assert row['interval']==pytest.approx(174)
    assert row['read']==194
    assert model.estimate(marks[:-1]) is None


def test_long_gap_prevents_peak_interpolation():
    assert model.estimate([Mark(t,t+20,y,0) for t,y in
                           [(-20,8),(12,5),(44,2),(80,4),(205,3)]]) is None


def test_masked_memory_does_not_use_a_complete_label():
    marks = [Mark(-55,-33,11,0),Mark(-19,0,8,0)]
    memory = model.Response(436.,.66)
    first = memory.predict(marks)
    memory.learn(first,300.,dict(interval=170.))
    nxt = memory.predict(marks)
    assert nxt['forecast']['partial']==nxt['forecast']['complete']
    assert nxt['forecast']['masked']!=nxt['forecast']['complete']
    memory.learn(nxt,None,dict(interval=230.))
    assert memory.predict(marks)['used']==dict(frozen=0,complete=1,partial=2,masked=2)
    assert first['forecast']['masked']==first['forecast']['frozen']
