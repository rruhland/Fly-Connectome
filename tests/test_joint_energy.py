import json
import subprocess

import numpy as np

from scripts.continual import low_energy, joint_energy as motor, startup_body as history


def test_acquired_motor_matches_js_and_commutes_with_joint_reordering():
    w = np.array(json.loads(motor.MODEL.read_text())['w'])[None]
    rng = np.random.default_rng(1329)
    queries,answers = [],[]
    order = [1,2,0]
    for _ in range(100):
        h,ratio,incoming = rng.uniform([-.5,.4,1.2],[13.,1.,2.7])
        body = rng.uniform(-.1,1.,3)
        origin = rng.integers(-18,19,3)
        u = rng.integers(-32,33,3)
        v = rng.integers(-8,9,3)
        def compute(ids):
            return motor.change(w,h,ratio,incoming,body[ids],origin[ids],u[ids][None],v[ids][None])[0]
        d = compute([0,1,2])
        np.testing.assert_array_equal(d[order],compute(order))
        assert abs(d).max()<=8 and abs(v-d).max()<=7
        queries.append([w[0].tolist(),h,ratio,incoming,body.tolist(),origin.tolist(),u.tolist(),v.tolist()])
        answers.append(d)
    js = """const {change}=require('./scripts/continual/energy_play.cjs');
    const q=JSON.parse(require('fs').readFileSync(0,'utf8'));
    process.stdout.write(JSON.stringify(q.map(x=>change(...x))))"""
    actual = json.loads(subprocess.check_output(['node','-e',js],input=json.dumps(queries),text=True))
    np.testing.assert_array_equal(answers,actual)


def test_branch_perturbations_preserve_activation_authority_and_rest_gain():
    rows = json.loads(motor.data.DATA.read_text())['rows']
    for r in rows:
        p = np.array(r['params'])
        variants = dict(low_energy.variants(p))
        assert len(variants)==6
        for q in variants.values():
            np.testing.assert_array_equal(q[107:115],p[107:115])
            np.testing.assert_array_equal(q[39:58:9],p[39:58:9])
        assert variants['early'][117]<p[117]<variants['late'][117]
        np.testing.assert_array_equal(p,r['params'])


def test_ready_profile_updates_only_after_completed_drops():
    saved = history.arm.Profile().save()
    session = history.Session(saved)
    folder = history.ready.ROOT/'example'
    a,b = [json.loads(p.read_text()) for p in sorted(folder.glob('*.json'))[:2]]
    before = session.choices([0.,0.,0.])
    assert session.update(a)
    first = session.choices([0.,0.,0.])
    assert session.update(b)
    now = session.choices([0.,0.,0.])
    np.testing.assert_array_equal(before['online'],now['broad'])
    np.testing.assert_array_equal(first['online'],now['one'])
    np.testing.assert_array_equal(now['online'][[1,0,2]],now['crossed'])
    assert not np.allclose(first['online'],now['online'])
