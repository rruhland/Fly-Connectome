import pytest
from scripts.continual import color_drop_score as score


def test_outage_is_after_twelve_sightings():
    d = dict(raw=[None]+[1]*19,gap=13,method='gap')
    d['history'] = [(None,None,v) for v in [None]+[1]*12+[None]*6+[1]]
    assert score.check_mask(d)==6
    d['history'][15] = (None,None,1)
    with pytest.raises(AssertionError):
        score.check_mask(d)
    d['gap'] = 12
    with pytest.raises(AssertionError):
        score.check_mask(d)


def test_gates_direction():
    stats = {k:dict(active=4,median=20.,gain=0,loss=0) for k in score.ROLES}
    for k in ('zero','orange_zero'):
        stats[k].update(active=0,median=50.)
    stats['one'].update(active=1,median=45.)
    stats['gap'].update(active=3,gain=1,loss=0)
    assert all(score.gates(stats).values())
    stats['orange_six'].update(loss=2)
    assert not score.gates(stats)['color']


def test_wrist_drop_records():
    result = score.report(False)
    assert result==score._read(score.ROOT/'results.json')
    assert all(len(r['trials'])==8 for r in result['rows'])
    assert len(result['rows'])==8
