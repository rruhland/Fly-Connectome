import json
import numpy as np
import pytest

from scripts.continual import sliding_drop as run, sliding_impact as fork


@pytest.mark.parametrize("mu",[0.,.02,.45])
def test_contact_impulse(mu):
    n = np.array([.6,0.,.8])
    v,w = np.array([.05,.15,.5]),np.array([-21.,0.,2.])
    face = np.array([.1,-.1,.25])
    arm = -run.RADIUS*n
    inertia = run.INERTIA*run.RADIUS**2
    a,b = run.slide(v,w,n,face,2.,mu)
    dv = a-v
    assert abs(dv@n)<1.e-14
    np.testing.assert_allclose(np.cross(arm,dv),inertia*(b-w),atol=1.e-14)
    assert (a-face)@(a-face)+inertia*b@b <= (v-face)@(v-face)+inertia*w@w+1.e-14
    if mu<.45:
        assert np.linalg.norm(dv)==pytest.approx(2*mu)
    else:
        assert np.linalg.norm(np.cross(a+np.cross(b,arm)-face,n))<1.e-14
    u = np.array([.1,.2,-.5])
    c,d = run.slide(v+u,w,n,face+u,2.,mu)
    np.testing.assert_allclose(c,a+u,atol=1.e-14)
    np.testing.assert_allclose(d,b,atol=1.e-14)


def test_native_movement_matches_host():
    d = json.loads((fork.ROOT/'results.json').read_text())
    with fork.runtime() as f:
        assert fork.verify(f,d['rows'])==pytest.approx(d['checks'],abs=1.e-7)
        with pytest.raises(ValueError):
            f(d['rows'][0]['params'][:-1],d['rows'][0]['commands'])
        for r in d['rows']:
            if 'params' not in r:
                assert r['seed'] in d['inactive']
                continue
            k = r['locked']['lock']
            assert r['locked']['commands'][:k]==r['commands'][0][:k]


def test_learning_on_held_out_rooms():
    from scripts.continual import sliding_skill_score as skill
    for g in range(4):
        rows = skill.sim.play.read(skill.run.path(g))
        skill.check(rows,g)
        initial = next(r for r in skill.sim.play.read(run.path(g)) if r['role']=='online')
        assert initial['trace']==rows[0]['trace']
        assert not any(t['started'] for t in rows[-1]['trace'])


def test_optical_memory_only():
    from scripts.continual import sliding_switch_score as switch
    for g in range(4):
        rows = switch.sim.play.read(switch.run.path(g))
        for name in switch.ROLES:
            history = [r for r in rows if r['role']==name]
            switch.audit(history,g,'shared')
            if name=='constant':
                assert all(r['optical_prior']==switch.run.INITIAL for r in history)
                assert history[0]['trace']==rows[0]['trace']
            elif name=='online':
                assert len({r['optical_prior'] for r in history})>1
