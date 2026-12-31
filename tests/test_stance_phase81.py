"""Public controller, receipt limits and preregistered comparison tests."""
import numpy as np
import pytest

from scripts.continual import stance_phase81 as policy, stance_phase81_score as score


def test_phase_unchanged_in_original_pose():
    rng=np.random.default_rng(810001)
    weights=rng.normal(0.,2.,policy.phase.WIDTH)
    expected=policy.phase.Phase(weights,policy.phase.Memory(),"frozen")
    player=policy.Readout(weights,np.zeros(3))
    q=np.zeros(3)
    rate=q.copy()
    for j in range(80):
        t=.08+j/30
        obs=(q,rate,.7*q,.55*rate,t,.06,np.cos(j),.02,.03,t-.02,.032,True)
        step=player.read(*obs)
        assert step==expected.read(*obs)
        rate=np.array(step)
        q+=rate
    assert player.memory.count==0


@pytest.mark.parametrize("position",(-16,-5,3,11,16))
def test_both_braking_and_rate_constraints(position):
    shift=np.array([0,position,position])
    rng=np.random.default_rng(81001+position)
    q=np.zeros(3)
    rate=q.copy()
    for j in range(128):
        w=rng.normal(0.,5.,policy.phase.WIDTH)
        player=policy.Readout(w,shift)
        step=np.array(player.read(q,rate,q,rate,.20,.065,.3,.04,-.10,.188,.03,True))
        assert max(abs(step-rate))<=4 and max(abs(step))<=8
        assert np.array_equal(np.rint(step),step)
        q+=step
        assert max(abs(q+shift))<=34 and max(abs(q))<=34
        rate=step


def test_setting_must_be_an_acquired_degree_of_freedom():
    for x in ([0,1,2],[17,0,0],[0,-17,-17],[0,.8,.8],[0,np.inf,2.]):
        with pytest.raises(ValueError):
            policy.Readout(np.zeros(policy.phase.WIDTH),x)


def test_leave_one_room_out_blocks_single_source_gain():
    def window(net):

        return {"all":{"pairs":{k:dict(combined=[{},dict(net=net,omitted=0),dict(net=1)])
                            for k in ("legacy","earlier","frozen","opposite")}}}
    results={"combined":window(8),"desk":window(0)}
    assert not any(score.advance(results).values())
    results["combined"]["all"]["pairs"]["legacy"]["combined"][1]["omitted"]=2
    assert not score.advance(results)["combined"]
    results["combined"]["all"]["pairs"]["frozen"]["combined"][1]["omitted"]=2
    assert score.advance(results)["combined"]


def test_changed_camera_reacquisition_after_restoration():
    from scripts.continual import stance_phase81_transfer as transfer
    p,view,kernel=transfer.setup("transfer",14)
    initial,changed,restored=[view(j)._streams for j in (1,4,6)]
    for a,b,c in zip(initial,changed,restored):
        assert a.rig==c.rig and a.cfg==c.cfg
        assert a.rig!=b.rig and a.cfg!=b.cfg
    assert p.shape==(8,192) and kernel.shape==(3,3,11)
    assert (p[:,142]>.2).all()
    assert np.unique(p[:,115:118],axis=0).shape[0]==8


def test_first_observation_has_no_other_arms_or_future_period():
    from scripts.continual import stance_phase81_live as live
    data,_,w=live.weights()
    stages=[live.old.memory.Memory(data,k) for k in ("carry","frozen","first","opposite")]
    for arm in stages:
        assert arm.propose().tolist()==[0,3,3]
    first=stages[0]
    changed=live.step(first,first.propose(),[.04,.2])
    assert changed["trace"]!=changed["retained"] and first.propose()[1]<3
    for other in stages[1:]:
        assert other.save()==changed["trace"]
    fresh=live.player(None,w,first.propose())
    assert fresh.brain.memory.save()==[.26,0] and fresh.brain.mode=="frozen"


def test_crossed_replay_limits_both_absolute_and_relative_targets():
    from scripts.continual import stance_phase81_cross as diagnostic
    targets=np.zeros((2,40,5))
    targets[:,:20,1:4]=34.
    targets[:,20:,1:4]=-34.
    neutral=np.array([[0,-16,-16],[0,16,16]])
    ends=np.array([37,24])
    output=diagnostic.follow(targets,neutral,ends)
    for arm,start,end in zip(output,neutral,ends,strict=True):
        q=arm[:,1:4]
        assert np.max(np.abs(q))<=34 and np.max(np.abs(start+q))<=34
        assert not np.diff(q[end-1:],axis=0).any()
        rate=np.diff(q[:end],axis=0,prepend=np.zeros((1,3)))
        assert np.max(np.abs(rate))<=8
        assert np.max(np.abs(np.diff(rate,axis=0,prepend=np.zeros((1,3)))))<=4


def test_changed_window_with_no_first_offer():
    from scripts.continual import stance_phase81_report as report
    data=score.delivery.read(score.ROOT/"desk.json.gz")
    groups=score.app.unpack(data)
    later={k:[r for r in v if r["j"] in (4,5)] for k,v in groups.items()}
    stats=report.inspect(later)["all"]
    assert stats["data"]["carry"]["n"]==16
    assert stats["data"]["carry"]["combined"][2]==sum(r["combined"]>=2 for r in later["carry"])
    assert stats["pairs"]["frozen"]["combined"][1]["net"]==(
        stats["data"]["carry"]["combined"][2]-stats["data"]["frozen"]["combined"][2])
