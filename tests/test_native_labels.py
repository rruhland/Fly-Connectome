from types import SimpleNamespace
import numpy as np
from scripts.continual import native_labels as job, native_labels_score as score
from scripts.continual import return_labels, return_labels_score


def small_bank():
    rng = np.random.default_rng(709)
    x = rng.normal(size=(12, 8, 14))
    g = x @ x.transpose(0, 2, 1) + np.eye(8)
    b = rng.normal(size=(12, 8))
    c = np.linalg.solve(g, b[..., None])[..., 0]
    return SimpleNamespace(stride=np.arange(1., 6.), prior=(c, g, b))


def test_label_is_not_reference_or_proposal_history():
    from scripts.continual.shared_moments import Joint
    bank = small_bank()
    joints = {k: Joint(bank, 'carry') for k in ('reset', 'issued', 'zero', 'rotated')}
    shadow = Joint(bank, 'rotated')
    rng = np.random.default_rng(1)
    for t in range(10):
        q, ref, u = rng.normal(size=(3, 5))
        sent = np.zeros(5) if t % 2 else .4*u
        for k, joint in joints.items():
            joint.observe(q, ref, True)
            joint.record(u)
            if k != 'reset':
                job.train_target(joint, k, sent)
            np.testing.assert_array_equal(joint.last, u)
            np.testing.assert_array_equal(joint.state, joints['reset'].state)
            np.testing.assert_array_equal(joint.gram, joints['reset'].gram)
        shadow.observe(q, ref, True)
        shadow.record(u)
        np.testing.assert_array_equal(joints['issued'].recent[-1][5], sent)
    np.testing.assert_array_equal(joints['rotated'].rhs, shadow.rhs)
    np.testing.assert_array_equal(joints['zero'].rhs, bank.prior[2])
    assert not np.allclose(joints['issued'].rhs, joints['reset'].rhs)
    arms = return_labels.memories(bank.prior, joints['reset'], shadow)
    np.testing.assert_array_equal(arms['full'][0], arms['confidence'][0])
    assert not np.allclose(arms['full'][1], arms['confidence'][1])


def test_predicted_labels_preserve_projected_policy():
    from scripts.continual.shared_moments import Joint
    bank = small_bank()
    model = Joint(bank, 'frozen')
    audit = score.confidence(model)
    for q, ref, u in np.random.default_rng(5).normal(size=(10, 3, 5)):
        model.observe(q, ref, False)
        model.record(u)
    assert audit['horizons'] == 45 and audit['max_gap'] < 1.e-10


def test_contact_requires_credit_and_upward_motion():
    events, impacts = [], []
    for i, speed in enumerate((.1, .05, .12, .14), 1):
        events.append(dict(kind='contact', time=i, index=i, impact=[.003, .004, .01],
                           center=[0., 0., 0.], normal=[0., 0., 1.]))
        impacts.append(dict(start=i, face_vz=speed, face_normal=speed))
    v = score.contacts(dict(tape=dict(events=events), stats=dict(credited=3), proof=dict(impacts=impacts)))
    assert [c['active'] for c in v['contacts']] == [True, False, True, False]
    assert v['active_prefix'] == 1
    assert v['contacts'][0]['radius_mm'] == 5.


def test_table_gain_cannot_offset_lost_opening():
    matching = dict(total=18, zeros=1, median=2.)
    summaries = dict(full=matching, baseline=matching)
    result = return_labels_score.decide(summaries, dict(baseline=dict(passed=True, opening_losses=1, rows=[])))
    assert result == dict(retained=True, transfer=False)


def test_motion_measurement_before_delivery():
    def trial(value):
        return dict(record=dict(history=[[None, [q]*5] for q in (0., .00001*value, 0., value, value)],
                                tape=dict(actions=[[value], [0], [0], [0], [0]])))
    assert score.timing(trial(0.), trial(.1)) == dict(action=0, raw=1, sampled_delivery=4)
