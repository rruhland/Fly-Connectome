import numpy as np
from scripts.continual import drop_feedback as job, drop_feedback_score as score


def test_rotated_evidence_changes_only_the_next_axis():
    zeros = np.zeros(5)
    desired = np.array([8.,0.,0.,0.,0.])
    for cls,j in ((job.prior.Adapter,0),(job.Scramble,1)):
        layer = cls('cold',np.ones((len(job.GRID),5)))
        layer.start(zeros)
        initial,_ = layer.command(zeros,desired)
        np.testing.assert_array_equal(initial,desired)
        _,gain = layer.command(zeros,zeros)
        assert gain[j]<.99
        np.testing.assert_allclose(np.delete(gain,j),1.)


def test_one_big_gain_or_nominal_loss_blocks_promotion():
    rows = [{role:dict(flights=6 if role=='adapt' else 5,error=0 if role=='adapt' else 1)
             for role in job.ROLES} for _ in range(4)]
    assert score.summarize(rows)['passed']
    rows[0]['ordinary_adapt']['flights'] -= 1
    assert not score.summarize(rows)['retained']
    for row in rows[1:]:
        row['scramble']['flights'] = 6
    assert not score.summarize(rows)['changed']


def test_first_change_is_request_time_even_when_effect_delayed():
    a = [dict(t=2*i,request=[i]*5) for i in range(3)]
    assert score.first_delta(a,a) is None
    assert score.first_delta(a,[a[0],a[2],a[2]])==2
