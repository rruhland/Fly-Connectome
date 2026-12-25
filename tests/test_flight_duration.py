from copy import deepcopy

import numpy as np
from scripts.continual import flight_duration as duration, duration_play as motor


def test_learn_only_from_allowed_flight_without_physics_labels():
    # The boolean allowed is the public release permission already in use.
    rows = duration.sim.play.read(duration.target.path(0))
    r = next(v for v in rows if v['role']=='startup')
    trace = [{k:v[k] for k in ('readout','effect','opening','stopped','obs')} for v in r['trace']]
    cues = duration.lessons(trace,r['delay_ms']*.001,motor.GRAVITY)
    assert len(cues)>0
    blocked = deepcopy(trace)
    for v in blocked:
        v['obs']['allowed'] = False
    assert duration.lessons(blocked,r['delay_ms']*.001,motor.GRAVITY)=={}
    m = motor.Memory('relearn')
    m.age = r['delay_ms']
    m.update_duration(blocked)
    assert m.model==[0.,0.]
    m.update_duration(trace)
    np.testing.assert_allclose(m.model,duration.stats(list(cues.values())),rtol=1.e-13)
    saved = motor.Memory('transfer')
    model = list(saved.model)
    saved.update_duration(trace)
    assert saved.model==model


def test_reconstruct_transfer_from_earlier_public_video():
    records = duration.load(duration.ROOT/'results.json',set())
    data = []
    for g in range(4):
        for r in duration.sim.play.read(duration.target.source.path(g)):
            if r['role']=='nearest':
                data.extend(duration.lessons(r['trace'],.05,motor.GRAVITY).values())
    x,y = np.asarray(data).T
    np.testing.assert_allclose(x@y/(x@x),records['slope'])
    assert all(records[k]==v for k,v in duration.grade(records['rows']).items())
    assert records['prefer']==[]


def test_scale_is_exactly_one_without_a_lesson():
    assert duration.slope(duration.stats([]))==0.
    assert duration.slope(duration.stats([(1.,-.1),(2.,-.2)]))==-.1


def test_json_replay_reproduces_duration_before_every_offer():
    for g in range(4):
        m = motor.Memory('relearn')
        for r in duration.sim.play.read(motor.path(g)):
            if r['role']!='relearn':
                continue
            assert 1+duration.slope(m.model)==r['duration']
            m.age = r['delay_ms']
            m.update_duration(r['trace'])
