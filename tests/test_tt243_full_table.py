from contextlib import closing

import numpy as np
import pytest

pytest.importorskip('mujoco')

from scripts.experimental import tt243_full_table as bench
from scripts.experimental import tt243_full_table_opponent as full
from scripts.experimental import tt37_opponent as old
from scripts.experimental.tt29_endurance import audit
from scripts.experimental.tt31_ready import centered


FIXTURE_SHOT = {'id': 12330, 'pos_x': -.021313704550266266, 'pos_y': -1.330338954925537,
                'pos_z': .4082707464694977, 'vel_x': -.18643756073882783,
                'vel_y': 5.041999706099669, 'vel_z': 1.5916843307468616,
                'w_vel_x': 35.39221189903934, 'w_vel_y': 12.605867849629192,
                'w_vel_z': 1.3630020945331385}
READY = (-.018739514895045623, -1.7453292519943222, -1.6899999999973687,
         1.5873654282042282, -.7202939324473441, -.1)


def test_continuous_bounce_support_and_independent_reception_stream():
    card = {'seed': 311632878, 'reply_seed': 59788144}
    got = np.array([full.draw(card, i) for i in range(1600)])
    bounds = np.array(full.BOUNDS)
    assert ((bounds[:, 0] < got) & (got < bounds[:, 1])).all()
    assert np.all(got.min(axis=0)-bounds[:, 0] < .008)
    assert np.all(bounds[:, 1]-got.max(axis=0) < .008)
    assert len(set(map(tuple, got))) == len(got)
    assert abs(np.corrcoef(got[:, 0], got[:, 1])[0,1]) < .1
    assert abs(np.corrcoef(got[:-1, 0], got[1:, 0])[0,1]) < .1
    assert abs(np.corrcoef(got[:-1, 1], got[1:, 1])[0,1]) < .1
    changed = dict(card, reply_seed=3)
    np.testing.assert_array_equal(full.draw(card, 0), full.draw(changed, 0))
    assert not np.array_equal(full.draw(card, 1), full.draw(changed, 1))
    np.testing.assert_array_equal(full.draw(card, 23), full.draw(card, 23))


def test_activation_is_scoped_to_standard_course_not_old_aim_semantics():
    c = {'seed': 38627831, 'reply_seed': 58719799, 'index': 0, 'profile': 'reach', 'opening': 'random'}
    previous, label = old.draw(c, 0, 'random', None)
    assert label=='random' and -1.34 < previous[1] < -1.22
    with bench.activated():
        assert bench.prior.mpc.arena is full.arena
        np.testing.assert_array_equal(bench.prior.course.draw(c, 0, 'random', None)[0], full.draw(c, 0))
        assert old.draw(c, 0, 'random', None)[0] == previous
    assert bench.prior.mpc.arena is old.arena
    assert bench.prior.course.draw(c, 0, 'random', None) == (previous, 'random')


def test_physical_far_carriage_achieves_both_deep_wing_targets_from_one_measured_launch_each():
    with centered(READY), closing(full.arena()) as a:
        for k, x in enumerate((-.72, .72)):
            target = [x,-1.32,4.,.6]
            c = {'id':12330, 'seed':243100+k, 'reply_seed':243000+k, 'diagnostic_target':target}
            a.launch(FIXTURE_SHOT, card=c)
            a.partner.reset(seed=c['seed'])
            actions=[]
            while True:
                u = np.zeros(a.action_size)
                _, _, done, capped, _ = a.exchange(u, bench.FAR_COMMAND)
                actions.append(u.tolist())
                if done or capped:
                    break
            assert a.launches==k+1
            physical = audit(a.events, opening_side=1)
            assert physical['opponent']==1 and physical['learner']==0
            landed = a.point_placements()['delivered'][0]['near_bounce']['location']
            assert np.linalg.norm(np.asarray(landed[:2]) - target[:2]) < .035
            assert a.partner.requests[0]['target']==target
            assert len(a.partner.requests)==1
            row = dict(actions=actions, events=a.events, score=physical, placements=a.point_placements())
            bench.validate_row(a,k,c,row,'full',240)
            assert list(bench.exchange_attempts(c,row,'full'))[0]['status']=='legal_within_10cm'


def test_natural_terminal_with_simultaneous_net_separation():
    from types import SimpleNamespace
    from scripts.experimental.tt19_view_full_game import digest_json

    t = 0.38125
    events = [
        dict(kind='point', side=-1, reason='own_half', time=t),
        dict(kind='separation', collider='net', time=t),
    ]
    arena = SimpleNamespace(launches=1, data=SimpleNamespace(time=t), control_dt=1/60,
                            terminated=True, truncated=False, steps=23,
                            partner=SimpleNamespace(reports=[], max_speed=0, max_angular_speed=0, max_force=0))
    card = dict(id=8753)
    row = dict(actions=[0]*23, events=events, score=audit(events, opening_side=1),
               placements=dict(card=card, requested=[]))
    bench.validate_row(arena, 0, card, row, 'full', 240)
    assert row['tt243']['stop'] == 'point'
    assert row['tt243']['event_sha256'] == digest_json(events)
    events[0] = dict(events[0], time=t-.002)
    with pytest.raises(ValueError, match='following point termination'):
        bench.validate_row(arena, 0, card, row, 'full', 240)
