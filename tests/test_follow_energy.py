import json
import subprocess

import numpy as np

from scripts.continual import lift_choice_fit as learned, lift_exit as exit_study


def test_allocation_and_action_match_js_without_joint_labels():
    model = json.loads(learned.MODEL.read_text())
    w = np.array(model['w'])[None]
    f = learned.make(model['motor'])
    rng = np.random.default_rng(1335)
    queries,answers,alphas = [],[],[]
    order = [1,2,0]
    for _ in range(160):
        h,ratio,incoming = rng.uniform([-10.,.35,1.1],[15.,.96,2.8])
        body = rng.uniform(-.1,1.,3)
        origin = rng.integers(-26,27,3)
        u = rng.integers(-34,35,3)
        v = rng.integers(-8,9,3)
        def compute(ids):
            return f(w,h,ratio,incoming,body[ids],origin[ids],u[ids][None],v[ids][None])[0]
        d = compute([0,1,2])
        np.testing.assert_array_equal(d[order],compute(order))
        assert abs(d).max()<=8 and abs(v-d).max()<=7
        queries.append([h,ratio,incoming,body.tolist(),origin.tolist(),u.tolist(),v.tolist()])
        answers.append(d)
        alphas.append(learned.allocation(w,h,ratio,incoming)[0])
    js = """const {choice}=require('./scripts/continual/lift_choice.cjs');
    const [m,q]=JSON.parse(require('fs').readFileSync(0,'utf8'));
    process.stdout.write(JSON.stringify(q.map(x=>choice(m,...x))))"""
    actual = json.loads(subprocess.check_output(['node','-e',js],input=json.dumps([model,queries]),text=True))
    np.testing.assert_array_equal(answers,[a['d'] for a in actual])
    np.testing.assert_allclose(alphas,[a['alpha'] for a in actual],atol=1.e-12,rtol=0)


def test_future_observation_does_not_change_prefix_or_revive_expired_motion():
    model = json.loads(learned.fit.MODEL.read_text())
    rows = json.loads(exit_study.DATA.read_text())['rows']
    w = np.array([model['best'][k] for k in ('pair','one')])
    for r in rows:
        if 'params' not in r:
            continue
        a,b = [learned.fit.act(r,w,.55,7.5,update) for update in (None,(6,9.,.73))]
        np.testing.assert_array_equal(a[:,:6],b[:,:6])
        for x in (a,b):
            u = np.array(r['commands'][0])
            n = r['length']
            assert np.all(x[:,:r['lock']]==u[:r['lock']])
            assert np.all(x[:,n:]==x[:,n-1:n])
            o = np.array(r['params'][110:115])
            assert abs(x-o).max()<=34 and abs(x).max()<=34
            assert abs(np.diff(x,axis=1,prepend=np.broadcast_to(o,(len(w),1,5)))).max()<=8


def test_side_search_leaves_pitch_and_release_unchanged():
    rows = json.loads(exit_study.DATA.read_text())['rows']
    r = next(r for r in rows if r.get('lock')==1)
    u = exit_study.pan(r)
    assert (u[:,:1]==u[0,:1]).all() and (u[:,:,1:4]==u[0,:,1:4]).all()
    assert (u[:,r['length']:]==u[:,r['length']-1:r['length']]).all()
