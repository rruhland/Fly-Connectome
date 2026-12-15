"""CL265 exploratory decomposition. Disentangle predicting an arrival from ranking actions."""
from pathlib import Path
import numpy as np
from . import depth_score as study
from .depth_score import ROOT,_read,_write,digest


def decompose(error):
    common = error.mean(axis=1,keepdims=True)
    def brier(x):
        return float(np.mean(np.sum(x*x,axis=-1)))
    a,b,c = brier(error),brier(common),brier(error-common)
    np.testing.assert_allclose(a,b+c,atol=1.e-12,rtol=0.)
    return dict(total=a,common=b,contrast=c)


def measure(train,test):
    y = test['labels']
    actual = np.eye(3)[y]
    scores = {}
    for k in ('online','global','nearest','permuted'):
        brain = study.practice(train,k)
        predictions = np.stack([brain.distribution(x) for x in test['x']])
        scores[k] = decompose(predictions-actual)
    return dict(n=len(y),no_legal=int(np.sum(~(y>0).any(1))),
                identical=int(np.sum(np.ptp(y,axis=1)==0)),
                changes=(y[:,:,None]!=y[:,None,:]).sum(0).tolist(),scores=scores)


def report():
    files = {Path(__file__),Path(study.__file__),ROOT/'results.json'}
    assert all(digest(p)==h for p,h in _read(ROOT/'results.json')['pins'].items())
    a,b = study.load(files)
    return dict(panels=[measure(b,a),measure(a,b)],pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})


if __name__=='__main__':
    _write(ROOT/'contrast.json',report())
