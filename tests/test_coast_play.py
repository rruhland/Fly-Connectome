import json
import subprocess
import numpy as np
import pytest

from scripts.continual import coast_play_score as coast, profile_evidence as evidence
from scripts.continual import residual_motion as residual, step_scale, command_overlap as overlap
from scripts.continual import supported_motor as fit, span_motor


def test_sequential_response_matches_batch_solve_and_resets_only_transients():
    prior = json.loads(residual.TABLE.read_text())['broad']
    rng = np.random.default_rng(1362)
    m = evidence.Response(prior)
    steps = []
    for _ in range(55):
        u,q = rng.standard_normal((2,3))
        m.tick(u,q)
        steps.append(dict(issued=[0,*u,0],encoder=q))
    np.testing.assert_allclose(m.w.reshape(3,8),coast.solve(steps,prior),rtol=0,atol=1.e-10)
    before = m.w.copy()
    m.reset()
    assert m.score==0 and m.q is None
    np.testing.assert_array_equal(m.w,before)
    with pytest.raises(ValueError):
        m.tick([1.,np.nan,1.],[1,2,3])


def test_prior_movements_only_and_node_rounding():
    rng = np.random.default_rng(1357)
    w = rng.standard_normal(40)
    k = rng.standard_normal((3,8))
    history = rng.integers(-8,9,(7,3))
    a = residual.features(k)
    k[:,0] = 1000
    for x,y in zip(a,residual.features(k),strict=True):
        np.testing.assert_array_equal(x,y)
    with pytest.raises(ValueError):
        residual.features(k[:2])
    js = """const {adjust}=require('./scripts/continual/coast_play.cjs');
const [w,k,p]=JSON.parse(process.argv[1]);
console.log(JSON.stringify(p.map((_,i)=>adjust(w,i-3,k,p.slice(0,i+1)))));"""
    actual = json.loads(subprocess.check_output(['node','-e',js,json.dumps(
        [w.tolist(),k.tolist(),history.tolist()])]))
    for i,d in enumerate(actual):
        past = np.zeros((1,3,7))
        past[0,:,:i+1] = history[:i+1].T
        value = residual.correction(w[None],i-3,past,a)
        np.testing.assert_array_equal(d,np.floor(value[0]+.5))


def test_small_writes_have_no_excess_and_large_writes_keep_their_terminal_gain():
    u = np.ones((25,3))*step_scale.STEP
    u[10:,1] += 18*step_scale.STEP
    _,t = step_scale.design(u)
    assert not t[:11].any() and t[11:,1].any() and not t[-1].any()
    f = step_scale.Fit(np.ones((3,9)),True)
    f.learn(u,u)
    np.testing.assert_allclose(f.predict(u)[-1],u[-1])


def test_saturation_identity_on_supported_history_and_stationary_prefix():
    u = np.array([[1,2,-3],[3,2,-5],[5,1,-5],[4,0,-4]],float)
    span,history = overlap.windows(u)
    np.testing.assert_array_equal(span[:3],u[:3])
    np.testing.assert_array_equal(span[3],u[3]-u[0])
    np.testing.assert_array_equal(history[0].reshape(3,3)[:,-1],u[0])
    bounds = overlap.limits([u,-u])
    np.testing.assert_array_equal(overlap.saturate(u,bounds),u)
    v = overlap.saturate(2*u,bounds)
    assert not np.array_equal(v,2*u)
    delta,_ = overlap.windows(v)
    assert np.all((delta>=bounds[0])&(delta<=bounds[1]))
    with pytest.raises(ValueError):
        overlap.saturate([[0.,1.,np.inf]],bounds)


def test_projector_matches_node_and_preserves_three_step_range():
    bounds = fit.bounds()
    rng = np.random.default_rng(1361)
    last = past = np.zeros(3)
    tests = []
    for request in rng.integers(-8,9,(1000,3)):
        d = np.clip(request,last-7,last+7)
        change = fit.project(d,last,past,bounds)
        assert np.max(abs(change-last))<=7
        assert np.max(abs(change))<=8
        assert np.all((change+last+past>=bounds[0])&(change+last+past<=bounds[1]))
        tests.append([d.tolist(),last.tolist(),past.tolist(),change.tolist()])
        last,past = change,last
    js = """const {project}=require('./scripts/continual/span_motor.cjs');
const [r,t]=JSON.parse(require('fs').readFileSync(0));
for(const [d,v,p,a] of t)require('assert').deepStrictEqual(project(d,v,p,r),a);"""
    subprocess.run(['node','-e',js],input=json.dumps([bounds.tolist(),tests]),text=True,check=True)
    assert span_motor.policy()==json.loads(span_motor.MODEL.read_text())


def test_complete_movement_windows_require_next_read_and_one_matching_record():
    from scripts.continual import sequence_overlap as match
    tape = [(i*33,[i*step_scale.STEP,0,0],[0,0,i*step_scale.STEP]) for i in range(5)]
    x,ends = match.windows(tape)
    assert ends.tolist()==[2,3]
    assert match.windows(tape[:3])[0].shape==(0,18)
    bank = x.copy()
    bank[0,0] += 5
    bank[1,-1] += 5
    assert match.compare(x[:1],bank).tolist()==[[True,False]]
    assert match.compare(x[:1],x).tolist()==[[True,True]]
    gap = [(t+(80 if i>=2 else 0),u,q) for i,(t,u,q) in enumerate(tape)]
    assert len(match.windows(gap)[0])==0
    with pytest.raises(ValueError):
        list(match.review([('a',tape)],[('another_name',tape)]))
