import json
import subprocess
import numpy as np
from scripts.continual import reuse_response_score as study
from scripts.continual.opening_replay import trajectory


def test_probability_update_recovers_permutation_and_restoration():
    rng = np.random.default_rng(1337)
    w = np.eye(8)[[0,3,5]]
    p = np.eye(6)[0]
    queries,expected = [],[]
    for i in (0,2,1,3,4,5,0):
        order = study.ORDERS[i]
        u = rng.normal(0,.4,(60,3))
        q = np.vstack([np.zeros(3),trajectory(u[:-1],w[list(order)])])
        loss,p = study.select(w,p,u,q)
        assert p.argmax()==i
        queries.append([dict(issued=[0.,*a,0.],encoder=[0.,*b,0.]) for a,b in zip(u,q,strict=True)])
        expected.append((loss,p.tolist(),i))
    js = """const {Association}=require('./scripts/continual/reuse_response.cjs');
    const [w,q]=JSON.parse(require('fs').readFileSync(0,'utf8'));
    const m=new Association(w);
    process.stdout.write(JSON.stringify(q.map(rows=>m.learn([0,0,0],rows))))"""
    out = json.loads(subprocess.check_output(['node','-e',js],input=json.dumps([w.tolist(),queries]),text=True))
    for a,(loss,p,i) in zip(out,expected,strict=True):
        np.testing.assert_allclose(a['loss'],loss,atol=1.e-12)
        np.testing.assert_allclose(a['p'],p,atol=1.e-12)
        assert a['idx']==i


def test_stationary_uninformative_history_preserves_most_likely_assignment():
    u = np.zeros((60,3))
    q = np.ones_like(u)
    for i,p in enumerate(np.eye(6)):
        loss,next_p = study.select(np.eye(8)[:3],p,u,q)
        np.testing.assert_allclose(loss,0)
        np.testing.assert_allclose(next_p,.8*p+.2/6)
        assert next_p.argmax()==i
