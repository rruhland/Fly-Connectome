from io import StringIO
import json
import subprocess

import numpy as np
import pytest

from scripts.continual import early_control as probe,sensor_recall as cue
from scripts.continual import body_camera,visual_write,varied_response,response_check


def fit():
    return json.loads(response_check.PRIOR.read_text())['results']['narrow']


def test_command_edits_preserve_limits_and_expiry():
    rng = np.random.default_rng(1264)
    origin = np.array([0,14,-12,0,0])
    u = [origin]
    for _ in range(45):
        a = np.clip(u[-1]+rng.integers(-8,9,5),-34,34)
        u.append(np.clip(a,origin-34,origin+34))
    u = np.stack(u)
    for d in probe.DIRECTIONS:
        for expiry in (7,11,29,46):
            out = np.array(probe.edit(u,origin,5,d,expiry))/probe.STEP
            assert abs(out).max()<=34 and abs(out-origin).max()<=34
            assert abs(np.diff(np.vstack((u[4],out)),axis=0)).max()<=8
            np.testing.assert_array_equal(out[expiry-5:],u[expiry:])
            np.testing.assert_array_equal(out[:,[0,4]],u[5:,[0,4]])


def test_powered_prefix_ends_at_first_weak_contact():
    h = dict(speed=.051,rise=.045)
    assert probe.length([h,h,dict(h,speed=.05),h])==1
    assert probe.length([h,dict(h,rise=.044),h])==0


def test_earlier_steering_only_uses_public_window():
    code = """const {adjust}=require('./scripts/continual/approach_play.cjs');
    const args=[[8,.031,false],[6,-.03,true],[7,-.03,false],[4,.04,false],[9,.04,false],[6,.02,false],[6,null,false]];
    console.log(JSON.stringify(args.map(([h,y,rev])=>adjust({h},[0,0,0],[0,0,0],y,rev))));"""
    values = json.loads(subprocess.check_output(['node','-e',code],text=True))
    for r,sign in zip(values[:3],[-1,-1,1],strict=True):
        np.testing.assert_array_equal(r['after'],[2*sign*probe.STEP]*3)
    assert values[3:]==[None]*4


def marks():
    for i in range(18):
        history = tuple((j*33.,[1.]*3 if j<i else None,[.2*j]*3) for j in range(min(6,i+1)))
        yield cue.Mark(i*33.-10,i*33.,float(i%4+1),.12*i,1.,history)


def test_unavailable_current_write_and_dense_prediction():
    h = list(marks())[5].history
    f = fit()
    m = body_camera.Learner(np.zeros((11,2)),f)
    for n in (2,5):
        u = np.array([r[1] for r in h[:n]])
        q = np.array([r[2] for r in h[:n+1]])
        assert m.assess(h,n)==pytest.approx(varied_response.score(u,q,n,np.array(f['bank'])))
    x = cue.signature([.97,.96,1.02],h[:3])
    assert x['appearance']==pytest.approx(.04)
    assert x['motion']==pytest.approx(.2)
    assert x['commands']==1.
    with pytest.raises(ValueError,match='future'):
        m.observe(cue.Mark(0,0,2.,1.,1.,h))


def test_delayed_learning_and_no_double_consolidation():
    m = visual_write.Memory(np.zeros((11,2)),fit(),[.1,.1],.01,'visual')
    lessons = 0
    for obs in marks():
        _,label = m.observe(obs)
        if label:
            lessons += 1
            assert label['at']<obs.read
        assert m.reset.n==lessons
        assert sum(v.n for v in m.fits)==0
    assert lessons>3 and m.surprise
    target = m.reset.target.copy()
    m.start()
    m.start()
    assert m.fits[1].n==lessons and m.fits[0].n==0
    np.testing.assert_allclose(m.fits[1].target,target)
    assert len(m.commits)==1


def test_review_keeps_incomplete_or_unsupported_measurements_visible():
    tape = [(i*33.,(0,0,0),(0,0,0)) for i in range(6)]
    assert response_check.compare(tape[:3],fit(),5) is None
    assert response_check.compare(tape,fit(),5)['state']=='no drive'
    tape[-1] = (200.,*tape[-1][1:])
    assert response_check.compare(tape,fit(),5)['state']=='check cadence'
    head = 'id,read_ms,cmd_shoulder_deg,cmd_elbow_deg,cmd_wrist_deg,enc_shoulder_deg,enc_elbow_deg,enc_wrist_deg\n'
    values = ''.join(f'1,{t},1,1,1,0,0,0\n' for t in (0,33,66))
    report, = response_check.review(StringIO(head+values))
    assert report['later'] is None and set(report['early']['by_axis'])=={'shoulder','elbow','wrist'}
    with pytest.raises(ValueError):
        response_check.review(StringIO(head+values.replace('1,0,1','1,1,1')))
