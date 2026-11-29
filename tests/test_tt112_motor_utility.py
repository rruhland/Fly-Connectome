import numpy as np

from scripts.experimental import tt112_motor_utility as motor


def test_paired_memory_flips_when_only_the_action_order_changes():
    s=np.array([[0.]*21,[1.]*21])
    a=np.array([[[-.2]*10,[.4]*10],[[.4]*10,[-.2]*10]])
    d=np.array([1.0,-.8])
    m=motor.Credit(s,a,d)
    est=m.contrast(s,a)@m.coef
    u,_=m.utility(s[0],a[0])
    np.testing.assert_allclose(est[0],u[0]-u[1],atol=1e-12)
    np.testing.assert_allclose(m.contrast(s,a[:,::-1])@m.coef,-est)
    assert est[0]>0 and est[1]<0
    assert (m.contrast(s,np.repeat(a[:,0:1],2,axis=1))==0.).all()


def test_six_issued_commands_obey_actual_slew_not_the_desired_path():
    stride=np.full(6,.10)
    goals=np.full((9,6),.40)
    u=motor.signed_head(goals,np.zeros(6),(stride,np.full(6,-.23),np.full(6,.23)))
    assert u.shape==(6,6)
    np.testing.assert_allclose(u[:,0],[.8,.8,.7,0.,0.,0.],atol=1e-10)
    assert motor.action(u).shape==(10,)


def test_registered_action_prefix_is_causal_and_never_shares_held_release():
    p=motor.protocol()
    assert not {r['id'] for r in p['train']}&{r['id'] for r in p['held']}
    assert all(r['impact_margin_s']>=p['horizon']*motor.MP.DT-1e-8 for table in ('train','held') for r in p[table])
    pair_draws=[tuple(r['draws']) for r in p['held']]
    assert set(pair_draws)=={(0,1)}
