import numpy as np
from scripts.continual import local_effects as axes, local_effects_score as opportunities
from scripts.continual import swing_room as room, swing_room_score as reserve
from scripts.continual import center_play as center, center_play_score as active


def test_approach_limit_depends_on_direction():
    q = np.array([-.98,.98,-.98,.98,0.])
    v = np.array([.04,-.04,-.04,.04,0.])
    limits = np.tile(np.array([.08,-1.,1.])[:,None],(1,5))
    np.testing.assert_allclose(room.deficit(q,v,limits),[.10,-.10,0.,0.,0.])
    np.testing.assert_array_equal(room.change(None,None,None,q,np.zeros(5),22,limits,1),
                                  np.zeros((len(room.ROLES),6)))


def test_mechanical_authority():
    assert opportunities.report()==axes._read(axes.ROOT/'results.json')


def test_reissue_all_free_approaches():
    assert reserve.report()==room._read(room.ROOT/'results.json')


def test_exact_center_control_at_original_cues():
    from scripts.experimental import tt1065_rotary_transfer as body
    arm = body.Arm()
    motor = center.Player(arm,False)
    for slot in range(4):
        records = room._read(room.ROOT/f'case-{slot}.json.gz')['rows']
        for r,(_,p,t,j,req,h) in zip(records,axes.source.cases(slot,set()),strict=True):
            motor.cue(h,req['sign'])
            u = axes.actor.movement(motor.bank,motor.aim,motor.rate,motor.clock,h['ref'])
            np.testing.assert_array_equal(u,r['u'][room.ROLES.index('center')])


def test_center_player_histories():
    assert active.report()==center._read(center.ROOT/'results.json')
