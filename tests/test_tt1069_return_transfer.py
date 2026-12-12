"""Task switch checks that do not require a graphics device."""
from pathlib import Path
import numpy as np
import pytest
from scripts.experimental import tt1065_rotary_transfer as arm
from scripts.experimental import tt1066_collision_transfer as impact
from scripts.experimental import tt1069_oriented_return as motor
from scripts.experimental import tt1071_unseen_switch as held
from scripts.experimental import tt1073_transfer_witness as witness
from scripts.experimental import tt1074_revisit as revisit
from scripts.experimental.tt4_transfer_trial import _read, _hash


def test_transferred_normal_and_local_motion():
    a = arm.Arm()
    q = np.asarray(held.W.READY)
    y = a.pose(q)[0]
    assert np.linalg.norm(y[:3]-held.W.CENTER)<.01
    assert y[5]>.99
    dx = np.array([.2,-.3,.4,-.1,-.2])*1e-4
    np.testing.assert_allclose(a.pose(q[:5]+dx)[0]-y,a.tangent(q)@dx,atol=1e-8)
    np.testing.assert_allclose(np.linalg.norm(a.pose([q,-q])[:,3:],axis=1),1.)
    assert _hash(arm.MODEL)==_read(arm.ROOT/'summary.json')['data']


def test_prior_sources_are_table_tennis_only():
    p = _read(arm.PLAN)
    assert len(p['optics'])==8
    assert all(Path(f).parent==arm.OPTICAL for f in p['optics'])
    assert _read(impact.PLAN)['source'].endswith('tt905_confirmation/carry-02.json.gz')
    m = _read(impact.MODEL)
    approach,out = np.array(m['observations']).T
    assert len(out)==320
    assert np.median(out/approach)==m['restitution']


def test_public_fit_at_nonstandard_gravity():
    p = np.array([.1,-1.,1.4])
    v = np.array([-.12,.17,-1.2])
    g = 11.7
    h = [[i,*(p+v*(i/60)-[0,0,.5*g*(i/60)**2])] for i in range(-9,1)]
    pp,vv = motor.T.ballistic(h,g)
    np.testing.assert_allclose(pp,p)
    np.testing.assert_allclose(vv,v)
    t = motor.T.crossing(p,v,1.1,g)
    assert np.isclose(p[2]+v[2]*t-.5*g*t*t,1.1)


@pytest.mark.parametrize('profile',held.P.CONFIRM)
@pytest.mark.parametrize('view',held.C.VIEWS)
def test_fresh_memory_and_separated_flights(profile,view):
    f = held.path(profile,view)
    z = _read(f)
    r = z['trial']
    a = _read(witness.ROOT/f.name)['replay']
    assert z['before']['trials']==0 and z['before']['g']==9.81
    assert z['before']['e']==_read(impact.MODEL)['restitution']
    assert a['digest']==_hash(f)
    assert len(a['verified'])==r['score']
    assert z['censored']==(r['reason'] is None)
    assert np.max(np.abs(r['actions']))<=.8
    assert not np.any(np.asarray(r['actions'])[:,5])
    assert a['nearest'][2]>0 and a['blade_gripper_m']<0


def test_task_boundaries_save_both_states():
    before = _read(revisit.GAME)
    switched = _read(revisit.ROOT/'switched.json')
    revisited = _read(revisit.ROOT/'revisited.json')
    assert switched['bounce']==revisited['bounce']==_read(revisit.BOUNCE)['after']
    assert switched['table']['state']==before['start']
    assert revisited['table']['state']==before['end']
