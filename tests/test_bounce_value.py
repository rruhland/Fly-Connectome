import gzip
import json
import numpy as np
import pytest

from scripts.continual import bounce_value, hold_success, action_evidence as evidence
from scripts.continual import servo_switch as motor, servo_switch_score as study


def test_partial_flight_does_not_erase_the_correction():
    assert bounce_value.read([])==[None,None]
    low = dict(rise_mm=22.5)
    high = dict(rise_mm=95.)
    assert hold_success.retention([low,None])==0
    assert evidence.utility([low,None])==.5
    assert hold_success.retention([low,dict(rise_mm=10.)])==.25
    assert hold_success.retention([high,high])==1.
    assert evidence.utility([high,high])==2.


def test_recall_requires_compatibility_even_for_high_flights():
    model = dict(local=dict(precision=np.eye(1),logdet=0.),
                 other=dict(precision=.01*np.eye(1),logdet=4.),slope=[.5])
    choices = [([1.],1.),([2.],4.),([12.],5.),([],42.),([1.],None)]
    assert evidence.recall(model,choices,[0,0,2,2,2],[1.])==dict(source=0,estimate=1.)
    assert evidence.recall(model,choices,[0,1,2,2,2],[1.])==dict(source=1,estimate=3.5)
    for view in ([],[-9.]):
        assert evidence.recall(model,choices,[2]*5,view)==dict(source=None,estimate=0.)


def test_response_memory_scores_only_the_previous_forecast_and_protects_models():
    m = motor.Memory(json.loads(study.profile.PRIOR.read_text())['broad'])
    m.begin()
    m.tick([1.,0,0],[0.,0,0])
    m.tick([1.,0,0],[.5,0,0])
    m.finish()
    w = m.archive[0].copy()
    m.begin()
    q = np.zeros(3)
    first = m.tick([1.,0,0],q)
    assert not m.loss.any()
    np.testing.assert_allclose(first['recall'],first['uniform'])
    previous = m.pending.copy()
    q[1] = .3
    m.tick([0.,1.,0],q)
    np.testing.assert_allclose(m.loss,np.minimum(abs(previous-q)/motor.STEP,5).mean(axis=1))
    assert np.isclose(m.weights.sum(),1.)
    m.finish()
    np.testing.assert_array_equal(w,m.archive[0])
    m.begin()
    with pytest.raises(ValueError):
        m.tick([1,2,np.nan],q)


def test_table_opening_uses_issued_commands_and_relative_angles():
    with gzip.open(study.SOURCE) as f:
        game = json.load(f)['games'][0]
    tape = study.opening(game)
    assert 2<=len(tape)<=120
    assert len(tape[0][1])==3 and not tape[0][2].any()
    assert tape[1][0]==1000/60


def test_grouping_protects_nonselected_profiles_and_does_not_learn_from_resets():
    from scripts.continual.infer_body import Memory
    memory = Memory(json.loads(study.profile.PRIOR.read_text())['broad'])
    for i in range(5):
        memory.begin()
        assert all(m.last is None for m in memory.live)
        memory.tick([1,0,0],[0,0,0])
        memory.tick([1,0,0],[.1,0,0])
        memory.total[2:] = 100.
        assert memory.finish()==(i if i<4 else None)
    saved = memory.archive.copy()
    memory.begin()
    memory.tick([0,1,0],[0,0,0])
    memory.tick([0,1,0],[0,.3,0])
    memory.total[:] = 100.
    memory.total[3] = 0.
    assert memory.finish()==1
    assert [m is n for m,n in zip(saved,memory.archive)]==[True,False,True,True]


def test_coast_marks_only_first_three_repeats_following_a_change():
    from scripts.continual.infer_body_score import coast
    assert coast([[x,0,0] for x in (0,0,1,1,1,1,1,1,2,2,2)])==[3,4,5,9]


def test_visibility_only_can_select_another_memory_without_moving():
    from scripts.continual.memory_signal import counts
    before = dict(source=2,first=[1],second=[2])
    row = dict(seed=9,predictions=dict(full=before,visible_rank=dict(before,source=1)))
    assert counts([row],'visible_rank')==dict(source=[9],target=[],final=[])
