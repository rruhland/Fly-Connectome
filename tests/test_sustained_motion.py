"""Causality, time units and held-command regressions for CL1174–78."""
from io import StringIO
from unittest.mock import patch

import numpy as np
import pytest

from scripts.continual import signed_hold as signed, signed_hold_score, sustained_motion as motion
from scripts.continual import frame_age as age, frame_age_score as scoring, opening_drive_score as drive


def tape(shift=(0,0,0)):
    return [(i*33.,tuple(np.asarray(shift)+np.array([1.,-1.,.5])*min(i,3)),
             tuple(np.asarray(shift)+np.array([.2,-.1,.03])*i)) for i in range(10)]


def test_signed_prediction_before_write_and_after_learning():
    def predict(t):
        return [p['m'] for _,_,p in signed.stream(t,{'m':signed.Memory()})]
    a = tape()
    b = a[:5]+[(165.,(9.,9.,9.),a[5][2])]
    np.testing.assert_allclose(predict(a)[:5],predict(b))
    np.testing.assert_allclose(predict(a),predict(tape((5,3,-10))),atol=1e-10)
    trials = list(enumerate([a,tape((3,-4,6)),a]))
    rows = signed.replay(trials,1)['rows']
    assert len(rows)==6
    signed_hold_score.verify(trials,1,rows)
    np.testing.assert_allclose(rows[0]['predictions']['frozen'],rows[3]['predictions']['frozen'])
    assert not np.allclose(rows[0]['predictions']['online'],rows[3]['predictions']['online'])


def test_reject_time_reversal_and_report_unobserved():
    header = ','.join(f'{k}_{j}_deg' for k in ('cmd','enc') for j in signed.data.AXES)
    with pytest.raises(ValueError,match='increasing'):
        list(signed.data.read(StringIO(f'id,read_ms,{header}\na,5,0,0,0,0,0,0\na,4,0,0,0,0,0,0')))
    rows = signed.replay([(0,tape()[:4])],0)['rows']
    assert signed.summary(rows)==dict(n=0,scores={})


def test_envelope_matches_original_first_window():
    rng = np.random.default_rng(54)
    q,u,taps = [rng.normal(size=s) for s in ((31,3),(30,3),(3,8))]
    model = dict(w=10,d=2.,gain=.5)
    values = motion.envelope(q,u,taps,model)
    assert len(values)==7
    assert values[0]==pytest.approx(motion.old.test.risk(q,u,taps,model))
    np.testing.assert_allclose(motion.envelope(q*0,u*0,taps,model),0)


def test_count_late_surge_and_refusal():
    values = {k:[0.]*7 for k in motion.MODES}
    values.update(online=[.51]*7,first=[1.]*5+[.5,.5],rigid=[1.]*4+[0.]*3)
    actual = [dict(path=2.*(i==4),speed=0.,flag=i==4) for i in range(13)]
    report = motion.grade([dict(actual=actual,values=values,seed=5)])
    scores = report['scores']
    assert report['clean']==5 and not report['passed']
    assert scores['online']['refused']==scores['short']['late']==scores['rigid']['at']==[5]
    assert scores['first']['problems']==0 and scores['first']['ticks']==5


def test_camera_age_inside_episode():
    panel = age.panel
    play = panel.play

    class Captured(Exception):
        pass

    def inspect(engine,g,item,last,learner):
        (key,level,angle,j),place,wrist,offset = item
        with play.view(g,key,place,wrist,offset),play.previous.ready.panel.mount(angle,level):
            rig,camera = play.sim.motor.prior.rig_for(key['mode'],True)
            stream = play.sim.play.desk.optics.Stream(rig,camera,False,key['seed'])
            assert stream.sensor.age*1000==pytest.approx(max(25,age.age(g,j)-20))
            assert panel.prior.old.prior.clocks.AGES==tuple(max(25,x-20) for x in age.wrist)
        raise Captured

    for g in range(4):
        with age.setup(g),patch.object(panel.changing_clock.source.base,'episode',inspect):
            items = list(panel.offers(g))
            assert sorted(t[0][1] for t in items[:-1])==sorted(panel.LEVEL*2)
            assert items[-1][0][1] is None
            for item in items:
                with pytest.raises(Captured),play.episode(None,g,item,None,age.Memory('drive')):
                    raise AssertionError


def test_opening_deadline_and_time_origin():
    t = dict(readout=dict(h=1.5,speed=.1,falling=True),obs=dict(now=.1),opening=True,
             effect=dict(n=0,request=dict(time=.65,effort=.1)))
    r = dict(trace=[t],contacts=[dict(time=.17,speed=.1)],seed=2)
    assert drive.verify_commands(r)==1
    timing = scoring.timing([r])
    assert timing['lead']==pytest.approx(70.) and timing['bias']==pytest.approx(-20.)
    t['effect']['n'] = 1
    with pytest.raises(AssertionError):
        drive.verify_commands(r)
