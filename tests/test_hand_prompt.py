from unittest.mock import patch

import numpy as np
import pytest

from scripts.continual import hand_prompt as trial, body_evidence as evidence, cross_axis as axes
from scripts.continual import body_evidence_score as score


@pytest.mark.parametrize('flags,expected',[
    ([],False),(['stability','edge'],False),(['alignment','wrist'],False),
    (['ball'],False),(['side_only_missing','stability'],True),(['top'],True)])
def test_only_specific_framing_feedback_changes_the_hand(flags,expected):
    assert trial.prompt(dict(flags=flags)) is expected


def test_controller_gets_same_learner_and_intervention_scatter():
    for g in range(4):
        for j,z in enumerate(trial.HEIGHTS[g]):
            assert 0.046<=trial.response(g,j)<=0.064
            assert z/1000-trial.response(g,j)>.15
    for role in trial.ROLES:
        a = trial.Memory(role)
        assert a.direction==1 and a.drive and a.role=='nearest'
        assert (a.method=='startup')==(role=='startup')


def test_unassisted_path_matches_archived_player():
    # A dependency loaded too early can silently bind the older optical player.
    play = trial.play
    reference = play.sim.play.read(trial.prior.path(0))[0]
    with trial.setup(0):
        first = next(play.offers(0))
        saved = []
        with (patch.object(trial,'HEIGHTS',((259,),)),
              patch.multiple(play,ROLES=('unassisted',),offers=lambda g:[first]),
              patch.object(play.sim.play,'save',lambda path,rows:saved.extend(rows))):
            play.generate(0)
    generated, = saved
    assert generated['preview'] is None and not generated['changed']
    assert generated['contacts']==reference['contacts']
    assert any(t['opening'] for t in generated['trace'])
    for a,b in zip(generated['trace'],reference['trace'],strict=True):
        assert all(a[k]==b[k] for k in ('issued','encoder','opening','effect'))


def initial():
    return dict(mean=[0.]*24,P=np.eye(24).tolist())


def test_cross_terms_and_direction_control():
    x = np.zeros((3,8))
    x[0,2] = .7
    y = np.array([0.,.5,-.5])
    for mode in ('ordinary','duplicate','coupled'):
        m = axes.Response(initial(),mode)
        m.update(x,y)
        p = m.predict(x)
        if mode=='coupled':
            assert p[1]>0 and p[2]<0
            np.testing.assert_allclose(m.predict(x,True),-p)
        else:
            assert not p.any()


def test_history_is_matched_to_dense_conditioning():
    rng = np.random.default_rng(1191)
    a = rng.normal(size=(24,24))
    prior = dict(broad=dict(mean=rng.normal(size=24),P=a.T@a+.1*np.eye(24)),cold=initial())
    model = evidence.Evidence(prior)
    assert model.n==0
    model.observe(np.zeros((3,8)),np.ones(3))
    assert model.n==0 and not model.logp.any()
    xx,xy = np.zeros((24,24)),np.zeros(24)
    for i in range(12):
        taps = rng.normal(size=(3,8))
        x = model.models['table'].features(taps)
        y = rng.normal(size=3)
        xx += x.T@x
        xy += x.T@y
        model.observe(taps,y)
        score.check(model,prior,xx,xy)
    assert model.n==12
    assert sum(evidence.probabilities(model.logp))==pytest.approx(1.)
    assert np.isfinite(model.weights()['adaptive']).all()


def test_repeated_channels_have_exact_equivalent_covariance():
    rng = np.random.default_rng(123)
    m = axes.Response(initial(),'duplicate')
    control = axes.Response(dict(mean=[0.]*24,P=(1+2*axes.FLOOR)*np.eye(24)),'ordinary')
    for _ in range(16):
        x = rng.normal(size=(3,8))
        y = rng.normal(size=3)
        np.testing.assert_allclose(m.predict(x),control.predict(x),atol=1.e-12)
        m.update(x,y)
        control.update(x,y)


def test_preview_does_not_set_player_camera_rotation():
    play = trial.play
    with trial.setup(0):
        first = next(play.offers(0))
        saved = []
        with (patch.multiple(play,ROLES=('retry',),offers=lambda g:[first]),
              patch.object(play.sim.play,'save',lambda path,rows:saved.extend(rows))):
            play.generate(0)
    generated, = saved
    assert generated['preview']['stamps'][0][-1]<-1.
    assert generated['leveling']['stamp']==generated['detections'][0]['gate']['stamp']>-.5


def test_installation_change_preserves_geometry_and_increases_top_margin():
    from scripts.continual import side_aim,desk_cameras
    original = desk_cameras.Rig().table()
    higher = side_aim.aim(original)
    np.testing.assert_allclose(higher.axes@higher.axes.T,np.eye(3),atol=1.e-12)
    assert higher.focal==original.focal and higher.eye is original.eye
    np.testing.assert_array_equal(higher.axes[0],original.axes[0])
    center = original.eye+original.axes[2]
    np.testing.assert_allclose(higher.project(center)-original.project(center),
                               [0,original.focal*np.tan(np.deg2rad(5))],atol=1.e-10)
