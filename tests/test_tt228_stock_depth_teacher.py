import numpy as np

from scripts.experimental import tt228_stock_depth_teacher as t
from scripts.experimental import tt228_camera_verification as v
from scripts.experimental.tt4_transfer_trial import _read


def test_fixed_physical_roles_and_true_original_arc_alternative():
    p=_read(t.PLAN)
    cases=p['cases']
    assert [s['id'] for s in cases]==[15285,3234,12968,7775,14183]
    assert cases[2]['delivery_sha256']==p['historical']['edge_offer_sha256']
    assert cases[2]['forks'][0]-cases[2]['forks'][1]>=12
    assert all(v['h_m']<1.00 and abs(v['x_m'])<.12 for v in cases[3:])
    assert -1.27 in p['ranges']['depths_m'] and -1.56 in p['ranges']['depths_m']
    assert t.RADIUS<.065 and p['ranges']['physical_nominees_per_low']==5


def test_motor_approach_shapes_do_not_assume_unbounded_servo():
    q=np.array([1.3,-1.0,-.06,1.45,.5]); v=np.full(5,-1.2)
    u=t.goal_path(np.zeros(5),q,v,np.full(5,.07),np.full(5,-1.7),np.full(5,1.6),.532,1.)
    assert len(u)>=32 and u.shape[1]==5 and np.max(abs(u))<=.8
    np.testing.assert_allclose(t.spline(len(u)).sum(axis=1),1.)
    base=np.zeros((62,6));base[:,5]=.03
    k=t.extend(u,base)
    assert k.shape==(t.H,6) and np.array_equal(k[:62,5],base[:,5])
    assert np.max(np.abs(k[:,:5]))<=.8


def test_evaluator_rejects_net_cord_help_before_own_legal_landing():
    ev=[dict(kind='net',time=.91),dict(kind='contact',side=1,time=1.08),dict(kind='legal_return',side=1,time=1.9)]
    assert not t.event_net(dict(events=ev,net_native_microsteps=[.91,2.23]))
    assert t.event_net(dict(events=ev,net_native_microsteps=[.91,1.724]))


def test_unlocked_early_stroke_and_independent_transfer_are_separate_claims():
    b=_read(v.p.OUT); rows={e['spec']['card']['id']:e for e in b['rows']}
    assert b['complete'] and all(e['same_native_incoming'] for e in rows.values())
    a=rows[12968]['arms']
    assert a['public-warp']['clean'] and not a['ordinary']['actual_paid'] and not a['late-only']['first_touch']
    assert a['public-warp']['context']['earliest_public_far_direction']['at']==46
    assert a['public-warp']['context']['first_usable_forecast']['at']==50
    c=rows[3395]['arms']
    assert not c['ordinary']['actual_paid'] and c['cue-independent']['powered_answer'] and c['public-warp']['powered_answer']
    assert t.RADIUS<c['public-warp']['first_touch']['radius_m']<c['cue-independent']['first_touch']['radius_m']
    assert all(not e['actual_paid'] for k in (2721,2707) for e in rows[k]['arms'].values())
    assert rows[11127]['arms']['public-warp']['clean'] and not rows[11127]['arms']['cue-independent']['actual_paid']
    q=_read(v.OUT)
    assert len(q['action_only_replays'])==9
    assert all(not r['clarity']['penetration_samples'] for r in q['action_only_replays'])
    assert not q['earliest_direction_diagnostic']['first_touch']
