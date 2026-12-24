import json
import subprocess
import numpy as np
from scripts.continual import response_population as study


def test_replay_and_prior():
    result,prior=study.report()
    assert result==json.loads((study.ROOT/'results.json').read_text())
    assert prior==json.loads((study.ROOT/'prior.json').read_text())
    assert all(x['n']==32 and min(np.linalg.eigvalsh(x['P']))>0 for x in prior)


def test_uncertainty_and_causality():
    training=study.training()[:2]
    test=next(study.panels())[0]
    def run(b):
        return json.loads(subprocess.check_output(['node','scripts/continual/response_population.cjs'],
            input=json.dumps(dict(training=training,panels=[[b]])),text=True))
    result=run(test)
    end=30
    prefix=run(test[:end]+[dict(q=[7]*3,u=[7]*3)])
    for k,p in result['result'][0].items():
        assert p[0][:end+1]==prefix['result'][0][k][0]
    base=np.asarray([0,.25,.5,.25,0,0,0,0])
    for i,m in enumerate(result['prior']):
        samples=[]
        for bout in training:
            u,q=(np.array([r[k][i] for r in bout]) for k in ('u','q'))
            du=np.diff(u,prepend=0)
            x=np.array([[du[j-k-1] if j>k else 0 for k in range(8)] for j in range(len(q))])
            inv=np.linalg.inv(x.T@x+.25*np.eye(8))
            samples.append((inv@(.25*base+x.T@np.diff(q,prepend=0)),inv))
        weights=np.stack([w for w,_ in samples])
        expected=sum(p for _,p in samples)/2+np.cov(weights.T,ddof=0)/(360/4096)**2
        np.testing.assert_allclose(m['P'],expected,atol=1e-9)
        np.testing.assert_allclose(m['w'],weights.mean(axis=0),atol=1e-9)
