import numpy as np
import pytest
from scripts.continual import drop_switch as run,drift_split as drift
from scripts.continual.desk_landmarks import Mark


def test_release_switches_are_independent_of_other_changes():
    for g in range(4):
        trials = list(run.offers(g))
        assert len(trials)==9 and trials[-1][0][1] is None
        for j in (3,6):
            first,second = trials[j-1:j+1]
            assert first[0][1:3]==second[0][1:3] and first[1:]==second[1:]
            assert run.shift(g,j-1)==run.shift(g,j)
            assert run.bias(g,j)==-run.bias(g,j-1)
        with run.setup(g):
            for (key,_,_,j),*_ in trials:
                world = run.play.sim.play.desk.World(None,key['seed'],'drop')
                noise = np.random.default_rng(key['seed']).random(5)[-1]*.110-.055
                assert world.velocity[1]==pytest.approx(run.bias(g,j)+noise)


def test_only_requested_memories_affect_pose_and_freezing():
    for role in run.ROLES:
        learner = run.Memory(role)
        assert learner.shift()==0
        learner.incoming.extend([-3.,1.])
        assert learner.shift()==(-1/learner.slope if role in ('both','startup') else 0)
        assert learner.room==(role!='narrow')
        assert learner.method==('startup' if role=='startup' else 'carry')


def arc(shear):
    for t in range(-60,241,30):
        dt = (t-90)/1000
        gap = 1+abs(dt)*52-dt*dt*120
        x = (7 if dt>0 else -2)*dt+shear*gap+3.
        yield Mark(t-5,t,gap,x)


def test_camera_projection_and_displacement_are_separate():
    for shear in (-.2,.35):
        r = drift.describe(arc(shear))
        assert r['low_ms']==85.
        assert r['adjusted']==pytest.approx(dict(incoming=-2,outgoing=7,change=9,shear=shear))
        assert abs(r['simple']['change']-9)>1.


def test_reject_partial_or_noncausal_views():
    assert 'issue' in drift.describe(list(arc(0))[:8])
    with pytest.raises(ValueError):
        drift.describe([Mark(1.,0.,1.,1.)])
    with pytest.raises(ValueError):
        drift.read('id,frame_ms,read_ms,gap_r,dx_r\na,0,2,1,nan')
    with pytest.raises(ValueError):
        drift.read('id,frame_ms,read_ms,gap_r,dx_r\na,0,2,1,1\nb,0,2,1,1\na,1,3,1,1')


def test_direction_updates_online_and_reverses_without_a_phase_bit():
    from scripts.continual.release_direction import Direction
    from scripts.continual.release_direction_score import predict
    memory = Direction()
    lessons = []
    for value in [None,0.,2.,1.,None,3.,-4.,-2.,0.,-3.,-1.,2.]:
        assert memory.predict()==pytest.approx(predict(lessons)['direction'])
        memory.learn(value)
        if value is not None:
            lessons.append(value)
        if value==-4.:
            assert memory.predict()<0


def test_margins_are_separate_from_current_opening_and_future_lows():
    from scripts.continual.camera_margin import review
    op = 'id,frame_ms,read_ms,gap_r,dx_r\n'
    body = 'id,read_ms,lift_mm\n'
    for key in ('1','2'):
        for i,h in enumerate([9,6,2,3,5,7,4,2,3]):
            op += f'{key},{i*32-10},{i*32},{h},0\n'
            body += f'{key},{i*32},{2*i}\n'
    a = review(op,body)
    assert a['1']['observations'][0]==dict(read=96.,forecast={},observed=-18.)
    b = review(op.replace('2,214,224,2,0','2,214,224,5,0'),body.replace('2,96,6','2,96,4'))
    assert b['2']['opening']==128 and 'second' not in b['2']
    assert all(x['forecast']==y['forecast'] and 'observed' not in y
               for x,y in zip(a['2']['observations'],b['2']['observations'],strict=True))
    with pytest.raises(ValueError):
        review(op,body.replace('2,96,6','2,97,6'))
    with pytest.raises(ValueError):
        review(op,body,-1)


def test_response_time_uses_read_clock_and_separates_true_contact(monkeypatch):
    from scripts.continual import margin_gap
    marks = [Mark(t-10,t,h,0.) for t,h in enumerate([9,6,2,3,5,7,4,2,3])]
    marks = [Mark(m.read*32-10,m.read*32,m.gap,m.dx) for m in marks]
    monkeypatch.setattr(margin_gap.eye,'sim_marks',lambda _:marks)
    r = dict(seed=1,contacts=[dict(time=.21),dict(time=.49)],
             detections=[dict(gate=dict(read=.15,verified=True))])
    row = margin_gap.inspect(r)
    assert row['reads']==[96.,128.,160.]
    assert row['margins']['optical']==[-22.,-54.,-86.]
    assert row['margins']['contact']==pytest.approx([144.,112.,80.])
    assert 'contact' not in margin_gap.inspect(dict(r,contacts=[]))['margins']
