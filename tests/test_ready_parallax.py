import json
import numpy as np
from scripts.continual import ready_parallax as study


def test_transverse_displacement_and_rejection():
    origin=[[100,110,12]]*5
    # A +10 degree image turn applied to a 20 mm upward movement.
    a=np.deg2rad(10.)
    after=[[100+20*np.sin(a),110-20*np.cos(a),12]]*5
    d=study.estimate(origin,after,[.001,0,.020])
    assert abs(d['rotation']-10)<1e-10 and abs(d['inferred']-2)<1e-10
    assert not study.estimate(origin,after[:2],[0,0,.020])['accepted']
    assert not study.estimate(origin,after,[.025,0,0])['accepted']
    assert not study.estimate(origin,origin,[0,0,.020])['accepted']


def test_gripper_local_mount_during_noncommuting_rotation():
    a=.15
    R=np.array([[np.cos(a),0,np.sin(a)],[0,1.,0],[-np.sin(a),0,np.cos(a)]])
    d=study.separation(np.array([.005,-.01,.025]),R)
    assert d['wrist']<1e-9 and d['wrong']>1 and d['side']>.1
    assert max(study.separation(np.array([.025,0.,0.]),np.eye(3)).values())<1e-9


def test_evaluation_including_stationary_and_abstained():
    d=json.loads((study.ROOT/'results.json').read_text())
    s=study.grade(d['rows'])
    assert s==d['summary']
    assert s['all']['n']==44 and s['first_visit']['n']==8
    assert not s['first_visit']['used'] and s['moving']['used']==24
    assert s['wrist']<1e-9 and not s['passed']
    assert s['moving']['inferred']['over3']==7
