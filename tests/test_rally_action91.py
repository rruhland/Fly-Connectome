"""Local regression, camera causality and reference envelopes, no simulator."""
import numpy as np

from scripts.continual import rally_action91 as action, rally_action91_audit as audit
from scripts.continual import rally_action91_report as report


def sample_inputs():
    return (np.array([.2,.98,.35,-.4,-4.,.1]),
            np.array([.8,-1.,-.3,1.54,-.2]),
            np.array([.01,.01,.02,-.02,.02]))


def test_equivariant_address():
    f,q,d = sample_inputs()
    right,side = action.address(f,q,d,True)
    left,other = action.address(f*[-1,1,1,-1,1,1],action.reflect(q,-1),d*[-1,1,1,1,-1],True)
    assert side==1. and other==-1.
    np.testing.assert_allclose(right,left,rtol=0.,atol=1.e-15)
    np.testing.assert_allclose(action.reflect(action.reflect(q,-1),-1),q)


def test_more_time_reduces_demand():
    _,q,_ = sample_inputs()
    v = np.r_[q+.08, np.zeros(6)]
    cap = np.full((2,5),.04)
    early = audit.debt(v,12.,q,cap)
    np.testing.assert_allclose(early,.50)
    assert np.all(audit.debt(v,16.,q,cap)<early)


def test_local_constant_reproduced():
    rng = np.random.default_rng(91)
    f,q,d = sample_inputs()
    x,side = action.address(f,q,d,True)
    code = np.r_[q,d,-2.]
    bank = action.Map(x+rng.normal(size=(200,11))*.01,np.tile(code,(200,1)),np.zeros(200))
    np.testing.assert_allclose(bank.read(x,side),code,rtol=0.,atol=1.e-13)


def test_rates_are_bounded_and_settle():
    f,q,d = sample_inputs()
    limits = np.tile(np.array([.08,-1.8,1.8])[:,None],(1,5))
    z = np.r_[q+.8,d,-3.]
    tape = action.rates(z,f,4,q,np.full(5,-.6),limits,action.response.Inverse.empty())
    assert tape.shape==(42,5)
    assert np.max(abs(tape))<=.8
    assert not np.any(tape[-8:])


def test_fresh_prefix_priority():
    cases = [dict(sample=dict(panel=p,index=[1,0,2])) for p in ('carry','reference','frozen')]
    census = [dict(role=p,branch='wide',index=[1,0,2],prefix=c)
              for p,c in [('carry','a'),('reference','a'),('frozen','b')]]
    assert report.distinct(cases,census)==[cases[0],cases[2]]


def test_no_future_camera_input():
    f,q,d = sample_inputs()
    x,side = action.address(f,q,d,True)
    skill = action.Map(np.tile(x,(128,1)),np.tile(np.r_[q,d,-2.],(128,1)),np.zeros(128))
    limits = np.tile(np.array([.08,-1.8,1.8])[:,None],(1,5))
    class Body:
        def pose(self,a):
            return np.tile([.1,-1.5,1.,0.,1.,0.],(len(a),1))
    def issue(extra):
        actor = action.Stroke([skill]*2,None,action.response.Inverse.empty(),
            (Body(),np.zeros(3)),limits,f,q-d,d,late=True)
        writes=np.array([actor.step(None if t<=4 else extra,q,q,d) for t in range(46)])
        np.testing.assert_array_equal(writes[:4],np.tile(d,(4,1)))
        assert len(actor.reads)==1
        return writes
    np.testing.assert_array_equal(issue(None),issue([1.,-1.,3.,4.,5.,6.]))


def test_support_depends_on_practice_only():
    from scripts.continual import rally_action91_live as live
    bank = action.Map(np.arange(140.)[:,None]*action.WIDTH,np.zeros((140,11)),np.arange(140.))
    np.testing.assert_allclose(live.estimate(bank,np.zeros(11)),9.5)
    costs=np.expm1([0.,1.,2.,3.,4.])
    np.testing.assert_allclose(live.fence(costs),np.expm1(6.))


def test_unsupported_keeps_original_at_and_after_decision():
    from scripts.continual import rally_action91_live as live
    f,q,d = sample_inputs()
    x,_ = action.address(f,q,d,True)
    bank = action.Map(np.tile(x,(128,1)),np.tile(np.r_[q,d,-2.],(128,1)),np.full(128,15.))
    limits = np.tile(np.array([.08,-1.8,1.8])[:,None],(1,5))
    class Body:
        def pose(self,a):
            return np.tile([.1,-1.5,1.,0.,1.,0.],(len(a),1))
    skill=live.Skill([bank,bank],[10.,10.],None,action.response.Inverse.empty(),(Body(),np.zeros(3)))
    actor=live.Wide(skill,limits,f,q-d,d)
    for k in range(15):
        u = d+k*.002
        np.testing.assert_array_equal(actor.step(None,q,q,u),u)
        if k<4:
            assert actor.use is None
        else:
            assert actor.use is False
    assert len(actor.stroke.frames)==5


def test_public_model_has_no_native_or_archive_reader():
    import ast
    from pathlib import Path
    from scripts.continual import rally_action91_live as live
    for module in (action,live):
        names = [a.name for n in ast.walk(ast.parse(Path(module.__file__).read_text()))
                 if isinstance(n,(ast.ImportFrom,ast.Import)) for a in n.names]
        assert not any(x in name for name in names for x in ('mujoco','_trial','_fit','_audit','_teacher'))
