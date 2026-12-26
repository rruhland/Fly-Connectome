"""Public data boundaries for transfer to the next attachment."""
from unittest.mock import patch
import pytest

from scripts.continual import mixed_install as run,pose_attribution as credit


def test_installed_clocks_and_remount_sequence():
    play = run.play
    class Captured(Exception):
        pass

    def inspect(engine,g,item,last,learner):
        (key,level,angle,j),place,wrist,offset = item
        with play.view(g,key,place,wrist,offset),play.previous.ready.panel.mount(angle,level):
            rig,camera = play.sim.motor.prior.rig_for(key['mode'],True)
            stream = play.sim.play.desk.optics.Stream(rig,camera,False,key['seed'])
            assert stream.sensor.age*1000==pytest.approx(run.SIDE[g][int(1<=j<5)])
            assert run.prior.prior.old.prior.clocks.AGES==run.WRIST
        raise Captured

    seeds = set()
    for g in range(4):
        with run.setup(g),patch.object(run.changing_clock.source.base,'episode',inspect):
            items = list(run.offers(g))
            a,b = run.ANGLES[g]
            assert [it[0][2] for it in items]==[a]*3+[b]*3+[a]*3
            assert sorted(t[0][1] for t in items[:-1])==sorted(run.LEVEL*2)
            assert items[-1][0][1] is None
            for item in items:
                seeds.add(item[0][0]['seed'])
                with pytest.raises(Captured),play.episode(None,g,item,None,run.Memory('full')):
                    raise AssertionError
    assert len(seeds)==36


def test_sensor_estimate_does_not_relax_motion_limits():
    assert run.Memory('limited').calibration is run.limited
    assert run.Memory('full').calibration is run.extended.infer
    assert not run.Memory('wait').drive
    assert run.Memory('anchor').role=='anchor'
    assert run.Memory('startup').method=='startup'
    assert all(not run.Memory(k).room for k in run.ROLES)


def test_interpolate_before_next_request():
    trace = [dict(obs=dict(now=i/30),encoder=[i,2*i,-i],
                  effect=dict(n=int(i>=3),request=dict(time=.5+(1.75 if i<3 else 3)/30)))
             for i in range(4)]
    assert credit.pose(trace)==pytest.approx(3.5)
    assert credit.pose(trace[:2]) is None
    assert credit.example([0],dict(adjusted=None),[0]*5,1.) is None
    e = credit.example([0],dict(adjusted=1.),[0,1,2,0,0],3.5)
    assert (e.command,e.measured)==(-2.,-2.5)
    assert credit.example([0],dict(adjusted=1.),[0,1,2,0,0],None).measured==-2.


def test_credit_is_carried_in_the_current_view():
    model = dict(local=dict(precision=[[1.]],logdet=0.),other=dict(precision=[[.1]],logdet=4.),slope=[2.])
    x = credit.Example([0.],1.,1.)
    assert set(credit.predict(model,x,[],[.25])['values'].values())=={1.5}
    examples = [None,credit.Example([.5],3.,2.),credit.Example([20.],42.,56.)]
    a = credit.predict(model,x,examples,[.25])
    assert (a['source'],a['n'])==(1,1)
    assert a['values']['nearest']==2.5 and a['values']['reverse']==3.5
    assert a['values']['measured']==a['values']['credit']==1.5
    assert a['values']['pair']==2.
    assert set(credit.predict(model,x,examples,None)['values'].values())=={1.}


@pytest.mark.parametrize("role,expected",[("measured",1.5),("reverse",2.5)])
def test_adjust_only_the_completed_flight(role,expected):
    from scripts.continual import grip_pose_play as trial,grip_pose_play_score as check
    lesson = dict(adjusted=2.)
    memory = trial.Memory(role)
    trace = [dict(i=i,obs=dict(now=i/30),encoder=[i,0,0],
                  effect=dict(n=int(i==3),request=dict(time=.5+1.5/30))) for i in range(4)]
    memory.observed = credit.pose(trace)
    assert check.pitch(dict(trace=trace))==pytest.approx(memory.observed)
    with patch.object(run.Memory,'update') as update:
        memory.update(None,None,lesson,[0,1,0,0,0])
        assert update.call_args.args[2]['adjusted']==pytest.approx(expected)
        assert memory.observed is None and lesson==dict(adjusted=2.)
        memory.update(None,None,lesson,[0,1,0,0,0])
        assert update.call_args.args[2]==lesson
        memory.observed = 1.
        memory.update(None,None,dict(adjusted=None),[0]*5)
        assert update.call_args.args[2]['adjusted'] is None and memory.observed is None
