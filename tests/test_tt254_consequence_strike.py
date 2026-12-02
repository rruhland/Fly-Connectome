import numpy as np

from scripts.experimental import tt254_consequence_strike as t, tt254_drive as drive


def test_public_target_uses_no_demo_and_face_is_unit_length():
    f = [.52, .08, 1.24, -.2, -2.2, 1.1, .1, .08]
    target, normal, extra, ball = t.geometry(f, -1.31, [0.,0.,0.])
    assert np.isclose(np.linalg.norm(normal),1.)
    assert normal[1] > .85 and extra > 0.
    assert np.allclose(ball - target, .026*normal)


def test_signed_visual_miss_updates_elevation():
    rows = [dict(strike=dict(param=[0.,0.,0.],feedback=dict(answered=False,paid=False,touch=False),
                             closest=dict(gap=.040,world_error=[0.,0.,.04])))]
    assert np.allclose(t.proposal(rows),[.028,0.,0.])


def test_electing_action_for_short_real_departure_increases_forward_drive():
    v=drive.choose([])
    row=dict(drive=dict(param=v.tolist(),outgoing=dict(predicted_landing_y=-.3)),
             strike=dict(feedback=dict(answered=False,paid=False,touch=True),closest=dict(gap=-.01)))
    q=drive.choose([row])
    assert q[3]>v[3] and np.allclose(v[:3],q[:3])


def test_fixed_protocol_seals_distinct_held_and_negative_control():
    d=t._read(t.PLAN)['assessment']
    assert {c['id'] for c in d[:t.BUDGET+1]}=={t.SOURCE}
    assert [c['id'] for c in d[-3:]]==[t.NEGATIVE,t.HELD,t.HELD]


def test_real_approach_is_not_mistaken_for_transferred_return():
    p=t._read(t.ROOT/'results.json')['played']['rows']
    d=t._read(t.ROOT/'drive-results.json')['drive']['rows']
    assert len(p)==10 and len(d)==7 and not p[0]['touch']
    assert sum(r['touch'] for r in p[1:-1])==8
    assert sum(r['flags']['touch'] for r in d[:-1])==5
    assert not any(r['answered'] or r['paid'] for r in p)
    assert not any(r['flags']['answered'] or r['flags']['paid'] for r in d)
    assert not (t.ROOT/'held.json.gz').exists()
    assert not (t.ROOT/'drive-held.json.gz').exists()


def test_exact_native_arrivals_and_low_negative_control():
    audit=t._read(t.ROOT/'native-spatial-audit.json')
    for b in audit.values():
        assert b['exact_original_incoming'] and b['low_negative_action_and_event_exact']
        assert b['distinct_adapted_tapes']==6
        assert b['closest_net_replay']['clearance']['penetration_samples']==0
    v=audit['played']['native_contacts'][audit['played']['closest_net_attempt']-1]
    assert -.095<v['first_bounce_xyz'][1]<-.090
    assert 30<=v['ideal_ordered_motion_ticks']<=32
