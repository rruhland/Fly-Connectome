from copy import deepcopy
import gzip
import json

import numpy as np
import pytest

from scripts.continual import ready_return as motor
from scripts.continual import ready_return_score as score


def examples():
    with gzip.open(motor.ROOT/'carry/part-0.json.gz') as f:
        return json.load(f)


def test_snapshot_pitch_parity_including_recovery():
    m = motor.Motor()
    assert score.snapshot(m,examples()[0])>18


def test_one_step_limits_and_missing_values():
    motor_fn = motor.Motor()
    rng = np.random.default_rng(1387)
    for _ in range(180):
        o = rng.integers(-21,22,3)
        u = np.clip(rng.integers(-34,35,3),-34-o,34-o)
        v = rng.integers(-8,9,3)
        d,b = motor_fn.propose(rng.uniform(-23,8),.59,2.,[.2,.8,.35],o,u,v,.71)
        assert 0<=b<=1 and max(map(abs,d))<=8
        assert abs(u+d).max()<=34 and abs(o+u+d).max()<=34
    with pytest.raises(ValueError):
        motor_fn.propose(1.,.6,2.,[.2,np.nan,.5],o,u,v,.6)
    with pytest.raises(ValueError):
        motor_fn.propose(1.,.6,2.,[.3,.6,.5],o,u,[9,0,0],.6)


def test_later_images_do_not_change_earlier_proposals():
    data = score.export.convert(examples()[0])
    altered = deepcopy(data)
    for t,m in zip(altered['samples'],altered['marks'],strict=True):
        if t['sampled']>data['active']+.2:
            m[1] = None
    a,b = [motor.Replay().drop(d) for d in (data,altered)]
    assert a['proposals'][:6] and a['proposals'][:6]==b['proposals'][:6]
    assert len(a['proposals'])>len(b['proposals'])
    assert b['next_prior']==b['prior']


def test_carry_uses_completed_lesson_and_measured_motion():
    session = motor.Replay()
    a,b = [score.export.convert(r) for r in examples()[:2]]
    first = session.drop(a)
    second = session.drop(b)
    assert second['prior']==first['next_prior']!=first['prior']
    assert second['body']!=first['body']
    with pytest.raises(ValueError):
        session.drop(a)


def test_invalid_reference_or_delivery_does_not_teach():
    original = score.export.convert(examples()[0])
    session = motor.Replay()
    for defect in ['delivery','ref','demo']:
        data = deepcopy(original)
        if defect=='delivery':
            data['samples'][0]['stamp'] = data['samples'][0]['sampled']+.01
        elif defect=='ref':
            data['exchanges'][-1]['ref'][1] += .12
        else:
            data['summary']['demo'] = True
        with pytest.raises(ValueError):
            session.drop(data)
        assert session.prior==.62 and session.arm.updates==0 and session.end is None
    assert session.drop(score.export.convert(examples()[-1]))['state']=='inactive'


def test_home_tracks_relative_ready_pose():
    original = score.export.convert(examples()[0])
    original['home'] = [0.]*5
    moved = deepcopy(original)
    base = np.array([.02,-.52,-.50,.99,-.72])
    moved['home'] = base.tolist()
    for t in moved['exchanges']:
        for k in ('q','ref','issued'):
            t[k] = (t[k]+base).tolist()
    a,b = [motor.Replay().drop(d) for d in (original,moved)]
    assert a['offset']==b['offset'] and any(a['offset'])
    assert [t['delta'] for t in a['proposals']]==[t['delta'] for t in b['proposals']]
    moved['home'][1] += .2
    with pytest.raises(ValueError):
        motor.Replay().drop(moved)
