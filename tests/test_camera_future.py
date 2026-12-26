from io import StringIO
import json

import numpy as np
import pytest

from scripts.continual import camera_future as model,side_future as side
from scripts.continual.camera_context import Context,describe
from scripts.continual.camera_credit import Credit
from scripts.continual.desk_landmarks import Mark


def marks(n=18):
    return [Mark(33*i,33*i+8,4.+2*np.cos(i*.4),i*.2+np.sin(.2*i)) for i in range(n)]


def weights():
    return np.array(json.loads(model.WEIGHTS.read_text())['weights'])


def test_every_update_matches_independent_batch_fit():
    prior = weights()
    runner = model.Learner(prior)
    x,y = [],[]
    for i,m in enumerate(marks()):
        pred,label = runner.observe(m)
        if label:
            assert 80<=m.frame-label['at']<=120 and m.read==label['received']
            trio = marks()[i-5:i-2]
            phi,_,linear = model.features(trio)
            x.append(phi)
            y.append(np.array([m.dx,m.gap])-linear)
        if pred:
            w = prior
            if x:
                u = np.vstack(x)
                w = np.linalg.solve(u.T@u+8*np.eye(11),u.T@np.vstack(y)+8*prior)
            phi,_,linear = model.features(marks()[i-2:i+1])
            np.testing.assert_allclose(pred['pred']['online'],linear+phi@w,atol=1.e-12)
    assert len(x)==13


def test_missing_labels_and_invalid_times():
    runner = model.Learner(weights())
    for m in marks(5):
        runner.observe(m)
    assert runner.online.n==0
    for m in marks()[5:11]:
        assert runner.observe(Mark(m.frame,m.read,None,None))==(None,None)
    assert runner.online.n==0 and not runner.pending
    with pytest.raises(ValueError):
        runner.observe(marks()[1])
    with pytest.raises(ValueError):
        runner.observe(Mark(400,390,0.,0.))


def test_cli_input_is_chronological_and_gives_same_earlier_forecasts():
    header = 'id,frame_ms,read_ms,gap_r,dx_r\n'
    block = ''.join(f'a,{m.frame},{m.read},{m.gap},{m.dx}\n' for m in marks())
    other = block.replace('a,','b,')
    one,two = model.review(StringIO(header+block+other))
    assert [one]==model.review(StringIO(header+block))
    assert two['prior']==len(one['rows'])
    assert one['rows'][0]['pred']['online']==two['rows'][0]['pred']['reset']
    with pytest.raises(ValueError):
        model.review(StringIO(header+block+other+block))


def test_only_current_statistics_are_archived():
    prior = weights()
    cue = describe(marks()[:3])
    runner = Context(prior,[cue+2])
    for _ in range(3):
        runner.start()
        for m in marks():
            runner.observe(m)
    assert runner.mass==2.
    runner.start()
    assert len(runner.records)==3
    for _,xx,xy in runner.records:
        np.testing.assert_array_equal(xx,runner.records[0][1])
        np.testing.assert_array_equal(xy,runner.records[0][2])
    for m in marks(3):
        pred,_ = runner.observe(m)
    assert pred['mass']==3.


def test_credit_updates_after_feedback_only_and_no_double_counting():
    prior = weights()
    standard = model.Learner(prior)
    gate = Credit(prior,[1.,1.],False)
    for _ in range(3):
        standard.start()
        gate.start()
        for m in marks():
            p,l = standard.observe(m)
            q,v = gate.observe(m)
            assert bool(l)==bool(v)
            if p:
                assert q['mass']==.5 if not gate.reset.n else 0<q['mass']<1
                np.testing.assert_allclose(p['pred']['online'],q['pred']['adaptive'],atol=1.e-10)
    with pytest.raises(ValueError):
        Credit(prior,[0.,1.])


def test_side_labels_use_only_delivered_observations():
    fitted = side.Model()
    drop = side.Drop(fitted,.040)
    obs = dict(shaft=dict(y=.02,vy=.1,raw_y=.01,raw_vy=.1,marks=4))
    for i in range(11):
        t = i/30
        packet = dict(obs,now=t,allowed=i>=5,frames=[[t,[310.,370.,76.]]],
                      samples=[dict(y=.04,t=t+.5,z=.1,vz=1.)])
        forecast,received = drop.tick(packet,[0]*3,[0]*3)
        if i<9:
            assert not received and fitted.n==0
        if i==9:
            assert len(received)==1 and fitted.n==1
            assert received[0]['pred']['retained']==pytest.approx(.03)
            assert forecast['retained']>.03
    with pytest.raises(ValueError):
        drop.tick(packet,[0]*3,[0]*3)


def test_edge_tracks_keep_lateral_motion_without_unlocking_release():
    from scripts.continual.edge_track import Track
    model = Track(.040)
    for i in range(4):
        now = .033*i
        obs = dict(shaft=None,samples=[dict(t=.5+now,y=.05+.1*now,vz=(-1)**i)],
                   allowed=i==3,now=now)
        grade = model.observe(obs)
        if i<3:
            assert not grade
    assert grade['track']==pytest.approx(.05+.1*(.099+.14))
    assert not model.observe(dict(shaft=None,now=.25,samples=[],allowed=True))
    with pytest.raises(ValueError):
        model.observe(dict(shaft=None,now=.26,samples=[dict(t=.8,y=.05)],allowed=True))
