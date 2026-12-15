import pytest
from scripts.continual import long_drop_score as score


def test_only_uninterrupted_flights_count():
    assert score.run.drop.j.s.base.consecutive([1,2,4,5])==2
    assert score.run.drop.j.s.base.consecutive([2,3,4])==0


def test_gains_need_both_grip_groups():
    values = {k:dict(gain=2,loss=0,thirty=2,alive=2,mae=15.) for k in score.ROLES}
    values['table'].update(thirty=3,mae=14.)
    assert all(score.gates(values,[values,values]).values())
    other = dict(values,one=dict(gain=1,loss=1))
    assert not score.gates(values,[values,other])['practice']
    values['table']['alive'] = 1
    assert not score.gates(values,[values,other])['timing']


def test_replay_prefix_change_detected():
    trial = dict(ticks=120,actions=[0]*120,events=[1])
    source = dict(history=[None]*120,trial=trial)
    extended = dict(history=[None]*720,trial=dict(actions=[0]*720,events=[1,2]))
    score.run.prefix(extended,source)
    extended['trial']['actions'][119] = 1
    with pytest.raises(AssertionError):
        score.run.prefix(extended,source)


def test_archive():
    result = score.report()
    assert result==score._read(score.ROOT/'results.json')
    assert all(len(row['trials'])==7 for row in result['rows'])
    assert len(result['rows'])==8
