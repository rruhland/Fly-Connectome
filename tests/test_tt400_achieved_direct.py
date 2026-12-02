import numpy as np

from scripts.experimental import tt400_achieved_direct as study
from scripts.experimental.tt4_transfer_trial import _hash, _read


def example():
    rng=np.random.default_rng(4001); W=rng.normal(0,.035,(41,5))
    W[[6,7,8,9,10]]+=.5*np.eye(5)
    W[[16,17,18,19,20]]+=.2*np.eye(5)
    q,v,old,lag,u,after,h=rng.uniform(-.25,.25,(7,5))
    return W,q,v,old,lag,u,after,h


def test_achieved_horizon_uses_first_command_jacobian_only():
    W,q,v,old,lag,u,after,h=example()
    center,J=study.horizon(W,q,v,old,lag,u,after,h)
    for axis in range(5):
        du=np.zeros(5);du[axis]=1.e-5
        value,_=study.horizon(W,q,v,old,lag,u+du,after,h)
        assert np.allclose((value-center)/1.e-5,J[:,axis],rtol=0,atol=1.e-9)


def test_a_single_bounded_correction_can_move_toward_achieved_teaching_target():
    W,q,v,old,lag,u,_,h=example();more=.17*np.array([-1,1,1,1,-1])
    g,_=study.horizon(W,q,v,old,lag,u+more,u,h)
    before,_=study.horizon(W,q,v,old,lag,u,u,h)
    du=study.deviation(W,q,v,old,lag,u,h,g)
    after,_=study.horizon(W,q,v,old,lag,u+du,u,h)
    assert np.max(abs(du))<=study.CAP and np.linalg.norm(g-after)<np.linalg.norm(g-before)


def test_both_complete_native_panels_and_executed_empirical_correction():
    d=_read(study.RESULT); assert d['plan_sha256']==_hash(study.PLAN)
    for panel in study.PANELS:
        r=d['panels'][panel]
        assert all(len(z['own'])==8 for z in r['roles'].values())
        actual={role:_read(study.path(role,panel)) for role in study.ROLES}
        assert actual['command']['cards']==actual['achieved']['cards']
        for role,tape in actual.items():
            assert r['tapes'][role]==_hash(study.path(role,panel))
            for game in tape['rows']:
                assert game['tt400']['role']==role and not game['tt386']['candidate_rollouts']
                assert not game['planner'] and not game['searches']
        a=actual['achieved']['rows']
        assert sum(z['tt400']['readouts'].get('inverse_over_0.06',0) for z in a)>0
